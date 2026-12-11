// obs-ai-matting — OBS filter for AI background matting (RVM via ONNX Runtime / GPU).
// Copyright (C) 2026 ale200x
//
// This program is free software; you can redistribute it and/or modify it under the
// terms of the GNU General Public License version 2 as published by the Free Software
// Foundation. See the LICENSE file. Distributed WITHOUT ANY WARRANTY.
//
// Inferencia en hilo aparte (baja latencia). Modos: transparente o blur.
#include <obs-module.h>
#include <graphics/graphics.h>
#include <util/platform.h>
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>
#include <memory>
#include <cmath>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <fstream>
#include <cstdlib>
#include <dlfcn.h>

// Ort::Half se llamo Ort::Float16_t en versiones recientes de ONNX Runtime
// (presente en el ORT 1.29 que usa este proyecto). Un solo alias mantiene el
// codigo legible y hace el cambio de nombre local al plugin.
using am_half = Ort::Float16_t;

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("obs-ai-matting", "en-US")

static bool file_exists(const std::string &p)
{
	std::ifstream f(p);
	return f.good();
}

// Resuelve la ruta del modelo: ajuste del filtro > $OBS_AI_MATTING_MODEL >
// carpeta de datos del plugin > rutas comunes.
static std::string resolve_model_path(obs_data_t *s)
{
	const char *set = s ? obs_data_get_string(s, "model_path") : nullptr;
	if (set && *set && file_exists(set)) return set;
	if (const char *env = getenv("OBS_AI_MATTING_MODEL"))
		if (*env && file_exists(env)) return env;
	const char *home = getenv("HOME");
	std::string h = home ? home : "";
	const char *xdg = getenv("XDG_DATA_HOME");
	std::string data = (xdg && *xdg) ? xdg : (h + "/.local/share");
	std::vector<std::string> cand = {
		h + "/.config/obs-studio/plugins/obs-ai-matting/models/rvm_resnet50.onnx",
		// instalación por paquete (el plugin vive en /usr, el modelo no se empaqueta)
		data + "/obs-ai-matting/models/rvm_resnet50.onnx",
		"/usr/share/obs-ai-matting/models/rvm_resnet50.onnx",
		h + "/ai-camera/models/rvm_resnet50.onnx",
	};
	for (auto &c : cand) if (file_exists(c)) return c;
	return cand.front();  // por defecto (aunque no exista aún)
}

struct am_filter {
	obs_source_t *context = nullptr;

	gs_texrender_t *texrender = nullptr;
	gs_stagesurf_t *stage = nullptr;
	gs_texture_t *out_tex = nullptr;
	uint32_t width = 0, height = 0;

	// settings
	std::atomic<int> mode{0};            // 0 transparente, 1 blur
	std::atomic<double> blur{22.0};
	std::atomic<double> alpha_gamma{1.0};
	std::atomic<int> matte_long{720};
	std::atomic<int> detail_ratio{100};  // downsample_ratio de RVM en porcentaje
	std::atomic<bool> detail_auto{false}; // dsr = clamp(512/ml, 0.1, 1) (guia RVM)
	std::atomic<bool> use_fgr{false};     // usar el color de primer plano del modelo
	std::atomic<int> memory_reset_sec{0}; // reset periodico de estados (0 = off)
	std::atomic<uint32_t> reset_request{0}; // boton "reset ahora"
	std::atomic<int> latency_mode{0};    // 0 frame emparejado, 1 frame actual
	uint8_t lut[256];                    // brillo+gamma (UI -> render)
	std::string model_path;

	// igualacion de luz + limpieza de mascara
	std::atomic<double> match_speed{0.04};
	std::atomic<double> match_max_gain{2.0};
	std::atomic<int> match_interval{1};
	uint32_t match_tick = 0;             // solo hilo grafico
	std::atomic<double> mask_contrast{0.0};
	std::atomic<int> mask_feather{0};

	// foco: elegir un sujeto con clic y seguirlo (desactivado por defecto)
	std::atomic<bool> focus_enabled{false};
	std::atomic<int> focus_x{50}, focus_y{50};   // porcentaje del frame
	std::atomic<int> focus_margin{8};            // dilatacion en px de alpha pequeno
	std::atomic<uint32_t> focus_version{0};      // cambia al mover el punto o activar
	float track_x = 0.5f, track_y = 0.5f;        // solo worker
	uint32_t seen_version = 0;
	bool tracking = false;
	bool no_fg_logged = false;                   // diagnostico "sin foreground" por version
	int last_fx = -1, last_fy = -1;              // solo hilo de UI (bookkeeping)
	bool last_focus = false;

	// onnx (solo el worker lo toca)
	Ort::Env *env = nullptr;
	Ort::Session *session = nullptr;
	std::unique_ptr<Ort::IoBinding> binding;
	bool cuda_active = false;
	bool iobinding_ok = true;
	Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
	std::vector<Ort::Value> rec;
	int rec_w = 0, rec_h = 0, rec_ratio = 0;
	bool ort_ok = false;
	bool fp16 = false;                   // dtype detectado de la sesion ONNX
	// buffers y contadores del worker (los lee solo el worker)
	std::vector<float> fgr_small;        // color del modelo en BGR, 3*pw*ph, 0..1
	int fgr_w = 0, fgr_h = 0;
	uint64_t dsr_log_ns = 0;             // log de dsr como maximo 1 vez/s
	uint64_t iobind_log_ns = 0;          // log de "IO binding active" 1 vez/s
	uint64_t last_reset_ns = 0;
	uint32_t seen_reset_req = 0;

	// buffers render-thread
	std::vector<uint8_t> bgra;           // frame staged+brillo (w*h*4)

	// handoff render -> worker
	std::thread worker;
	std::mutex in_mtx;
	std::condition_variable in_cv;
	std::vector<uint8_t> in_bgra;
	int in_w = 0, in_h = 0;
	bool in_new = false;
	std::atomic<bool> stop{false};

	// salida worker -> render
	std::mutex out_mtx;
	std::vector<float> out_alpha;
	std::vector<uint8_t> out_bgra;       // mismo frame usado para calcular out_alpha
	std::vector<float> out_fgr;          // BGR 0..1, 3*out_fgr_w*out_fgr_h
	int out_fgr_w = 0, out_fgr_h = 0;
	int out_w = 0, out_h = 0;

	// --- instrumentacion (OBS_AI_MATTING_STATS=1) ---
	// La metrica que importa es la EDAD del frame mostrado: como el render compone
	// el frame que produjo el alpha (no el actual), la latencia del filtro es
	// exactamente cuanto tardo ese frame en volver del worker.
	bool stats_on = false;
	uint64_t in_ts = 0;                  // ts de captura del frame entregado (in_mtx)
	uint64_t out_ts = 0;                 // ts de captura del frame de out_alpha (out_mtx)
	uint64_t st_infer_ns = 0;            // acumulados del worker (bajo out_mtx)
	uint32_t st_infer_n = 0;
	// acumulados del hilo grafico (sin mutex: solo los toca am_render)
	uint64_t st_infer_acc_ns = 0, st_render_ns = 0, st_age_ns = 0;
	uint32_t st_infer_acc_n = 0, st_render_n = 0, st_age_n = 0, st_deliver_n = 0;
	uint64_t st_last_log = 0;
	float out_fg_mean[3] = {0, 0, 0};    // media BGR 0..1 del sujeto (pond. por alfa)
	bool out_fg_valid = false;

	// --- igualar luz con el fondo ---
	std::atomic<bool> auto_match{false};
	std::atomic<double> match_strength{0.7};
	std::mutex bg_mtx;                   // protege bg_name + bg_weak (UI <-> render)
	std::string bg_name;
	obs_weak_source_t *bg_weak = nullptr;
	int bg_retry = 0;                    // countdown de reintentos de resolucion
	gs_texrender_t *bg_texrender = nullptr;
	gs_stagesurf_t *bg_stage = nullptr;  // BG_W x BG_H fijo
	bool rendering_bg = false;           // guard de reentrancia (solo hilo grafico)
	uint32_t frame_idx = 0;
	int bg_miss = 0;                     // muestreos de fondo fallidos consecutivos
	// estado del match (solo render thread)
	float bg_mean[3] = {0, 0, 0};        // media BGR 0..1 del fondo
	bool bg_valid = false;
	float auto_gain[3] = {1, 1, 1};      // ganancias suavizadas (EMA)
	float baked_gain[3] = {1, 1, 1};     // ultimo valor horneado en auto_lut
	uint8_t auto_lut[3][256];            // gain por canal B/G/R (identidad si off)
};

static constexpr int BG_W = 64, BG_H = 36;   // tamano del muestreo del fondo

static void rebuild_lut(am_filter *f, double gain, double gamma)
{
	for (int i = 0; i < 256; i++) {
		double v = i / 255.0;
		if (gamma != 1.0) v = pow(v, gamma);
		v *= gain;
		f->lut[i] = (uint8_t)std::clamp(v * 255.0, 0.0, 255.0);
	}
}

static void reset_states(am_filter *f)
{
	static float zero = 0.f;
	// Almacenamiento estatico: CreateTensor no copia, solo referencia la memoria.
	static am_half zero16(0.f);
	f->rec.clear();
	for (int i = 0; i < 4; i++) {
		int64_t shp[4] = {1, 1, 1, 1};
		if (f->fp16)
			f->rec.push_back(Ort::Value::CreateTensor<am_half>(f->mem, &zero16, 1, shp, 4));
		else
			f->rec.push_back(Ort::Value::CreateTensor<float>(f->mem, &zero, 1, shp, 4));
	}
	f->rec_w = 0;
	f->rec_h = 0;
	f->rec_ratio = 0;
}

// ONNX Runtime carga libonnxruntime_providers_cuda.so con dlopen, pero ese .so
// NO enlaza libcudnn (no aparece en sus NEEDED): da por hecho que los simbolos
// de cuDNN ya estan en el espacio global del proceso. Cuando quien hospeda el
// plugin no la ha cargado —el caso de OBS—, el provider falla con
// "undefined symbol: cudnnGetConvolutionBackwardDataAlgorithm_v7" y CUDA queda
// descartado. Cargarla nosotros con RTLD_GLOBAL antes de pedir el provider
// resuelve esos simbolos. Verificado con onnxruntime-opt-cuda 1.29.0-2 +
// cudnn 9.25.1.1 (Arch/CachyOS): sin esto la inferencia caia a CPU y pasaba de
// ~35 ms a ~250 ms por frame, en silencio.
static bool preload_cudnn()
{
	static int state = -1;   // -1 sin intentar, 1 cargada, 0 no se pudo
	if (state >= 0) return state == 1;
	for (const char *name : {"libcudnn.so.9", "libcudnn.so"}) {
		if (dlopen(name, RTLD_NOW | RTLD_GLOBAL)) {
			blog(LOG_INFO, "[obs-ai-matting] preloaded cuDNN (%s)", name);
			state = 1;
			return true;
		}
	}
	blog(LOG_INFO, "[obs-ai-matting] could not preload cuDNN (%s)", dlerror());
	state = 0;
	return false;
}

static void ort_init(am_filter *f)
{
	// El binding guarda una referencia a la sesion: hay que soltarlo primero.
	f->binding.reset();
	f->cuda_active = false;
	delete f->session; f->session = nullptr;
	delete f->env; f->env = nullptr;
	f->ort_ok = false;
	if (!file_exists(f->model_path)) {
		blog(LOG_ERROR, "[obs-ai-matting] modelo no encontrado: %s "
			"(descarga rvm_resnet50.onnx, ver README)", f->model_path.c_str());
		return;
	}
	try {
		f->env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "obs-ai-matting");
		bool cuda = false;
		for (auto &p : Ort::GetAvailableProviders()) {
			if (p == "CUDAExecutionProvider") cuda = true;
		}

		// Que el proveedor figure como disponible no garantiza que sus bibliotecas
		// puedan cargarse (por ejemplo, tras una actualización de CUDA/cuDNN). En
		// ese caso no debemos dejar el filtro vivo pero sin máscara: reintentamos
		// con una sesión nueva que usa el proveedor CPU integrado.
		if (cuda) {
			preload_cudnn();   // ver comentario arriba: sin esto el provider no carga
			try {
				Ort::SessionOptions so;
				so.SetIntraOpNumThreads(1);
				OrtCUDAProviderOptions cu{};
				cu.device_id = 0;
				so.AppendExecutionProvider_CUDA(cu);
				f->session = new Ort::Session(*f->env, f->model_path.c_str(), so);
				f->cuda_active = true;
				blog(LOG_INFO, "[obs-ai-matting] CUDA ON");
			} catch (const std::exception &e) {
				delete f->session; f->session = nullptr;
				blog(LOG_WARNING, "[obs-ai-matting] CUDA not available (%s); "
					"trying CPU fallback", e.what());
			}
		}

		if (!f->session) {
			f->cuda_active = false;
			Ort::SessionOptions so;
			unsigned int threads = std::thread::hardware_concurrency();
			so.SetIntraOpNumThreads((int)std::clamp(threads, 1u, 8u));
			so.SetInterOpNumThreads(1);
			f->session = new Ort::Session(*f->env, f->model_path.c_str(), so);
			// Ruidoso a proposito: el filtro SIGUE FUNCIONANDO, solo que ~7x
			// mas lento, asi que la degradacion no se nota como una rotura
			// sino como "hoy va raro" y puede durar semanas sin diagnosticarse.
			blog(LOG_ERROR, "[obs-ai-matting] *** CPU FALLBACK ACTIVE *** matting is "
			     "running on the CPU: ~250 ms per frame instead of ~35 ms, which shows "
			     "up as half a second of lag on the virtual camera. The CUDA provider "
			     "could not be loaded - see the Troubleshooting section of the README.");
		}
		// Un mismo binario acepta rvm_resnet50_fp32.onnx y ..._fp16.onnx:
		// detectamos el dtype de la primera entrada (src) de la sesion ya creada,
		// asi funciona igual con provider CUDA que con el fallback CPU.
		f->fp16 = false;
		try {
			Ort::TypeInfo ti = f->session->GetInputTypeInfo(0);
			f->fp16 = (ti.GetTensorTypeAndShapeInfo().GetElementType() ==
			           ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
		} catch (const std::exception &e) {
			blog(LOG_WARNING, "[obs-ai-matting] no se pudo detectar el dtype (%s); "
			     "asumiendo FLOAT32", e.what());
		}
		blog(LOG_INFO, "[obs-ai-matting] input dtype: %s",
		     f->fp16 ? "FLOAT16" : "FLOAT32");
		f->binding = std::make_unique<Ort::IoBinding>(*f->session);
		f->iobinding_ok = true;
		if (f->cuda_active)
			blog(LOG_INFO, "[obs-ai-matting] IO binding ON (GPU-resident states)");
		reset_states(f);
		f->ort_ok = true;
		blog(LOG_INFO, "[obs-ai-matting] modelo: %s", f->model_path.c_str());
	} catch (const std::exception &e) {
		blog(LOG_ERROR, "[obs-ai-matting] onnx init: %s", e.what());
		f->binding.reset();
		f->cuda_active = false;
		f->ort_ok = false;
	}
}

static void resize_alpha(const float *src, int sw, int sh, float *dst, int dw, int dh)
{
	for (int y = 0; y < dh; y++) {
		float fy = (y + 0.5f) * sh / dh - 0.5f;
		int y0 = (int)floorf(fy); float wy = fy - y0;
		int y0c = std::clamp(y0, 0, sh - 1), y1c = std::clamp(y0 + 1, 0, sh - 1);
		for (int x = 0; x < dw; x++) {
			float fx = (x + 0.5f) * sw / dw - 0.5f;
			int x0 = (int)floorf(fx); float wx = fx - x0;
			int x0c = std::clamp(x0, 0, sw - 1), x1c = std::clamp(x0 + 1, 0, sw - 1);
			float a = src[y0c*sw+x0c], b = src[y0c*sw+x1c];
			float c = src[y1c*sw+x0c], d = src[y1c*sw+x1c];
			dst[y*dw+x] = (a*(1-wx)+b*wx)*(1-wy) + (c*(1-wx)+d*wx)*wy;
		}
	}
}

// Like resize_alpha, pero para 3 planos BGR apilados (src=sw*sh*3 en 0..1,
// dst=dw*dh*3 en 0..255). Cada plano se interpola igual que la mascara.
static void resize_planes_bgr(const float *src3, int sw, int sh, float *dst3, int dw, int dh)
{
	const size_t splane = (size_t)sw * sh, dplane = (size_t)dw * dh;
	for (int c = 0; c < 3; c++) {
		const float *sp = src3 + c * splane;
		float *dp = dst3 + c * dplane;
		for (int y = 0; y < dh; y++) {
			float fy = (y + 0.5f) * sh / dh - 0.5f;
			int y0 = (int)floorf(fy); float wy = fy - y0;
			int y0c = std::clamp(y0, 0, sh - 1), y1c = std::clamp(y0 + 1, 0, sh - 1);
			for (int x = 0; x < dw; x++) {
				float fx = (x + 0.5f) * sw / dw - 0.5f;
				int x0 = (int)floorf(fx); float wx = fx - x0;
				int x0c = std::clamp(x0, 0, sw - 1), x1c = std::clamp(x0 + 1, 0, sw - 1);
				float a = sp[y0c*sw+x0c], b = sp[y0c*sw+x1c];
				float cc = sp[y1c*sw+x0c], d = sp[y1c*sw+x1c];
				dp[(size_t)y*dw+x] = ((a*(1-wx)+b*wx)*(1-wy) +
				                      (cc*(1-wx)+d*wx)*wy) * 255.f;
			}
		}
	}
}

// Desenfoque de caja separable sobre el alpha pequeno (pw x ph). r=0: no-op.
// Solo toca el buffer de alfa: los planos de color se dejan intactos.
static void box_blur_alpha(std::vector<float> &a, int w, int h, int r)
{
	if (r <= 0 || a.size() != (size_t)w * h) return;
	std::vector<float> tmp(a.size()), dst(a.size());
	for (int y = 0; y < h; y++) {
		for (int x = 0; x < w; x++) {
			double sum = 0;
			for (int k = -r; k <= r; k++)
				sum += a[(size_t)y * w + std::clamp(x + k, 0, w - 1)];
			tmp[(size_t)y * w + x] = (float)(sum / (2 * r + 1));
		}
	}
	for (int y = 0; y < h; y++) {
		for (int x = 0; x < w; x++) {
			double sum = 0;
			for (int k = -r; k <= r; k++)
				sum += tmp[(size_t)std::clamp(y + k, 0, h - 1) * w + x];
			dst[(size_t)y * w + x] = (float)(sum / (2 * r + 1));
		}
	}
	a.swap(dst);
}

// Aísla al sujeto bajo el punto focal: componente conectado + dilatacion suave.
// Solo el worker lo llama, sobre el alpha pequeno (pw x ph). OFF = no-op.
static void apply_focus_lock(am_filter *f, std::vector<float> &small, int pw, int ph)
{
	if (!f->focus_enabled.load() || pw <= 0 || ph <= 0) return;

	uint32_t version = f->focus_version.load();
	if (version != f->seen_version) {
		f->track_x = std::clamp(f->focus_x.load() / 100.0f, 0.f, 1.f);
		f->track_y = std::clamp(f->focus_y.load() / 100.0f, 0.f, 1.f);
		f->tracking = false;
		f->no_fg_logged = false;
		f->seen_version = version;
	}

	int tx = std::clamp((int)(f->track_x * pw), 0, pw - 1);
	int ty = std::clamp((int)(f->track_y * ph), 0, ph - 1);
	const float threshold = 0.35f;
	const size_t n = (size_t)pw * ph;
	const int max_r = std::max(8, std::min(pw, ph) / 12);

	// Busca en anillos cuadrados expandiendose desde el punto seguido.
	int sx = -1, sy = -1;
	for (int r = 0; r <= max_r && sx < 0; r++) {
		for (int dy = -r; dy <= r && sx < 0; dy++) {
			for (int dx = -r; dx <= r; dx++) {
				if (std::max(std::abs(dx), std::abs(dy)) != r) continue;
				int x = tx + dx, y = ty + dy;
				if (x < 0 || y < 0 || x >= pw || y >= ph) continue;
				if (small[(size_t)y * pw + x] >= threshold) { sx = x; sy = y; break; }
			}
		}
	}
	if (sx < 0) {
		// Fuera del anillo: toma el pixel de foreground mas cercano de todo el
		// frame (distancia al cuadrado). Con '<' estricto gana el menor indice.
		long long best = -1;
		for (int y = 0; y < ph; y++) {
			for (int x = 0; x < pw; x++) {
				size_t i = (size_t)y * pw + x;
				if (small[i] < threshold) continue;
				long long dx = x - tx, dy = y - ty;
				long long d = dx * dx + dy * dy;
				if (best < 0 || d < best) { best = d; sx = x; sy = y; }
			}
		}
	}
	if (sx < 0) {
		// Ni un solo pixel sobre el umbral en todo el frame.
		if (f->stats_on && !f->no_fg_logged)
			blog(LOG_INFO, "[obs-ai-matting] focus: no foreground near focal point");
		f->no_fg_logged = true;
		return;  // no tocar small
	}

	// BFS 4-conectado desde la semilla, con centroide ponderado por alfa.
	std::vector<uint8_t> visited(n, 0);
	std::vector<int> q, selected;
	q.reserve(n);
	selected.reserve(std::min<size_t>(n, 4096));
	double wsum = 0, cx = 0, cy = 0;
	int seed = (size_t)sy * pw + sx;
	visited[seed] = 1;
	q.push_back(seed);
	for (size_t head = 0; head < q.size(); head++) {
		int idx = q[head];
		selected.push_back(idx);
		int x = idx % pw, y = idx / pw;
		float a = small[idx];
		wsum += a; cx += a * x; cy += a * y;
		const int nb[4] = {x > 0 ? idx - 1 : -1, x + 1 < pw ? idx + 1 : -1,
		                   y > 0 ? idx - pw : -1, y + 1 < ph ? idx + pw : -1};
		for (int j = 0; j < 4; j++) {
			int ni = nb[j];
			if (ni >= 0 && !visited[ni] && small[ni] >= threshold) {
				visited[ni] = 1;
				q.push_back(ni);
			}
		}
	}
	if (selected.size() < (size_t)std::max(8, pw * ph / 2000)) return;

	// Dilatacion cuadrada (Chebyshev) separable: O(pw*ph*margin) en vez de
	// O(selected*margin^2). visited marca exactamente los pixeles seleccionados.
	int margin = std::clamp(f->focus_margin.load(), 1, 24);
	std::vector<uint8_t> keep_h(n), keep(n);
	for (int y = 0; y < ph; y++) {
		size_t row = (size_t)y * pw;
		for (int x = 0; x < pw; x++) {
			int x0 = std::max(0, x - margin), x1 = std::min(pw - 1, x + margin);
			uint8_t v = 0;
			for (int xx = x0; xx <= x1 && !v; xx++) v = visited[row + xx];
			keep_h[row + x] = v;
		}
	}
	for (int y = 0; y < ph; y++) {
		for (int x = 0; x < pw; x++) {
			int y0 = std::max(0, y - margin), y1 = std::min(ph - 1, y + margin);
			uint8_t v = 0;
			for (int yy = y0; yy <= y1 && !v; yy++) v = keep_h[(size_t)yy * pw + x];
			keep[(size_t)y * pw + x] = v;
		}
	}
	std::vector<float> keepf(n);
	for (size_t i = 0; i < n; i++) keepf[i] = keep[i] ? 1.f : 0.f;
	box_blur_alpha(keepf, pw, ph, std::max(1, margin / 2));
	for (size_t i = 0; i < n; i++) small[i] *= keepf[i];

	if (wsum > 0) {
		f->track_x = std::clamp(f->track_x + 0.25f * ((float)(cx / wsum) / pw - f->track_x),
		                        0.f, 1.f);
		f->track_y = std::clamp(f->track_y + 0.25f * ((float)(cy / wsum) / ph - f->track_y),
		                        0.f, 1.f);
	}
	if (f->stats_on && !f->tracking)
		blog(LOG_INFO, "[obs-ai-matting] focus lock: x=%.3f y=%.3f area=%zu",
		     f->track_x, f->track_y, selected.size());
	f->tracking = true;
}

// corre RVM sobre buf BGRA(W,H) -> out (W*H alpha) + media BGR del sujeto
// ponderada por alfa (para igualar luz con el fondo). Solo el worker llama esto.
static void run_matting(am_filter *f, const uint8_t *buf, int W, int H, std::vector<float> &out,
			float fg_mean[3], float *fg_weight)
{
	int ml = f->matte_long.load();
	float sc = (float)ml / std::max(W, H);
	int mw = std::max(16, ((int)lround(W * sc) / 16) * 16);
	int mh = std::max(16, ((int)lround(H * sc) / 16) * 16);
	// El binding (y la ruta estandar) necesitan siempre 4 estados validos.
	if (f->rec.size() != 4) reset_states(f);

	// Reset manual (boton) o periodico de la memoria del modelo.
	uint64_t now = os_gettime_ns();
	uint32_t req = f->reset_request.load();
	int reset_sec = f->memory_reset_sec.load();
	bool do_reset = (req != f->seen_reset_req) ||
	                (reset_sec > 0 &&
	                 now - f->last_reset_ns >= (uint64_t)reset_sec * 1000000000ULL);
	if (do_reset) {
		reset_states(f);
		f->seen_reset_req = req;
		f->last_reset_ns = now;
		blog(LOG_INFO, "[obs-ai-matting] model memory reset");
	}

	// Guia oficial RVM: downsample_ratio = 512 / lado_largo, limitado a [0.1, 1].
	float dsr;
	if (f->detail_auto.load())
		dsr = std::clamp(512.0f / (float)ml, 0.1f, 1.0f);
	else
		dsr = (float)std::clamp(f->detail_ratio.load(), 25, 100) / 100.0f;
	int dsr_key = (int)lround(dsr * 100.0f);
	if (f->stats_on && now - f->dsr_log_ns >= 1000000000ULL) {
		blog(LOG_INFO, "[obs-ai-matting] downsample_ratio=%.3f key=%d", dsr, dsr_key);
		f->dsr_log_ns = now;
	}

	// Los estados recurrentes de RVM dependen del tamano espacial y del dsr.
	if (f->rec_w != mw || f->rec_h != mh || f->rec_ratio != dsr_key) {
		reset_states(f);
		f->rec_w = mw;
		f->rec_h = mh;
		f->rec_ratio = dsr_key;
	}

	std::vector<float> src((size_t)3 * mw * mh);
	for (int y = 0; y < mh; y++) {
		int sy = std::min(H - 1, (int)((y + 0.5f) * H / mh));
		for (int x = 0; x < mw; x++) {
			int sx = std::min(W - 1, (int)((x + 0.5f) * W / mw));
			const uint8_t *p = &buf[((size_t)sy * W + sx) * 4];
			src[(0*mh+y)*mw+x] = p[2] / 255.f;
			src[(1*mh+y)*mw+x] = p[1] / 255.f;
			src[(2*mh+y)*mw+x] = p[0] / 255.f;
		}
	}
	int64_t src_shape[4] = {1, 3, mh, mw};
	int64_t dsr_shape[1] = {1};
	const char *in_names[6] = {"src","r1i","r2i","r3i","r4i","downsample_ratio"};
	const char *out_names5[5] = {"pha","r1o","r2o","r3o","r4o"};
	const char *out_names6[6] = {"pha","fgr","r1o","r2o","r3o","r4o"};
	const bool want_fgr = f->use_fgr.load();
	if (want_fgr) { f->fgr_small.clear(); f->fgr_w = f->fgr_h = 0; }

	// El modelo FP16 espera src y los estados en FLOAT16; downsample_ratio sigue
	// siendo FLOAT32 en ambos modelos. src16 vive hasta despues de Run().
	std::vector<am_half> src16;
	if (f->fp16) {
		src16.reserve(src.size());
		for (float v : src) src16.push_back(am_half(v));
	}

	// Un solo juego de tensores de entrada: BindInput guarda REFERENCIAS, asi
	// que src_val/dsr_val/f->rec deben vivir hasta despues de Run.
	Ort::Value src_val = f->fp16
		? Ort::Value::CreateTensor<am_half>(f->mem, src16.data(), src16.size(), src_shape, 4)
		: Ort::Value::CreateTensor<float>(f->mem, src.data(), src.size(), src_shape, 4);
	Ort::Value dsr_val = Ort::Value::CreateTensor<float>(f->mem, &dsr, 1, dsr_shape, 1);

	std::vector<Ort::Value> outs;
	bool used_binding = false;
	if (f->cuda_active && f->iobinding_ok && f->binding) {
		auto &b = *f->binding;
		Ort::MemoryInfo cuda_mem("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
		try {
			// Los valores CUDA del frame anterior ya se movieron a f->rec:
			// hay que soltar las referencias antes de volver a enlazar.
			b.ClearBoundInputs();
			b.ClearBoundOutputs();
			b.BindInput("src", src_val);
			const char *rin[4] = {"r1i", "r2i", "r3i", "r4i"};
			for (int i = 0; i < 4; i++) b.BindInput(rin[i], f->rec[i]);  // const ref
			b.BindInput("downsample_ratio", dsr_val);
			b.BindOutput("pha", f->mem);               // CPU: se lee aqui
			if (want_fgr) b.BindOutput("fgr", f->mem); // CPU
			const char *rout[4] = {"r1o", "r2o", "r3o", "r4o"};
			for (int i = 0; i < 4; i++) b.BindOutput(rout[i], cuda_mem);  // GPU
			f->session->Run(Ort::RunOptions{nullptr}, b);
			outs = b.GetOutputValues();
			used_binding = true;
			if (f->stats_on && now - f->iobind_log_ns >= 1000000000ULL) {
				blog(LOG_INFO, "[obs-ai-matting] IO binding active");
				f->iobind_log_ns = now;
			}
		} catch (const std::exception &e) {
			f->iobinding_ok = false;  // fallback permanente, sigue funcionando
			blog(LOG_WARNING, "[obs-ai-matting] IO binding failed (%s); using standard path",
			     e.what());
			try { b.ClearBoundInputs(); b.ClearBoundOutputs(); } catch (...) {}
		}
	}

	try {
		if (!used_binding) {
			// Ruta estandar: la misma secuencia de siempre (mueve los estados).
			std::vector<Ort::Value> ins;
			ins.push_back(std::move(src_val));
			for (int i = 0; i < 4; i++) ins.push_back(std::move(f->rec[i]));
			ins.push_back(std::move(dsr_val));
			outs = want_fgr
				? f->session->Run(Ort::RunOptions{nullptr}, in_names, ins.data(), 6, out_names6, 6)
				: f->session->Run(Ort::RunOptions{nullptr}, in_names, ins.data(), 6, out_names5, 5);
		}
		auto shp = outs[0].GetTensorTypeAndShapeInfo().GetShape();
		int ph = (int)shp[2], pw = (int)shp[3];
		const float *pha = nullptr;
		std::vector<float> pha_f;  //Conversion FP16 -> float, con vida suficiente.
		if (f->fp16) {
			const am_half *pha16 = outs[0].GetTensorData<am_half>();
			pha_f.resize((size_t)pw * ph);
			for (size_t i = 0; i < pha_f.size(); i++) pha_f[i] = pha16[i].ToFloat();
			pha = pha_f.data();
		} else {
			pha = outs[0].GetTensorData<float>();
		}

		// fgr (RGB, 0..1) -> planos BGR del pipeline: 0=B, 1=G, 2=R.
		if (want_fgr) {
			auto fshp = outs[1].GetTensorTypeAndShapeInfo().GetShape();
			int fp = (int)fshp[2], fpw = (int)fshp[3];
			if (fp == ph && fpw == pw) {
				const float *fgr = nullptr;
				std::vector<float> fgr_f;
				if (f->fp16) {
					const am_half *f16 = outs[1].GetTensorData<am_half>();
					fgr_f.resize((size_t)3 * pw * ph);
					for (size_t i = 0; i < fgr_f.size(); i++) fgr_f[i] = f16[i].ToFloat();
					fgr = fgr_f.data();
				} else {
					fgr = outs[1].GetTensorData<float>();
				}
				const size_t plane = (size_t)pw * ph;
				f->fgr_small.resize(3 * plane);
				for (size_t i = 0; i < plane; i++) {
					f->fgr_small[i] = fgr[2 * plane + i];           // B
					f->fgr_small[plane + i] = fgr[plane + i];       // G
					f->fgr_small[2 * plane + i] = fgr[i];           // R
				}
				f->fgr_w = pw;
				f->fgr_h = ph;
			}
		}

		double ag = f->alpha_gamma.load();
		float mc = (float)f->mask_contrast.load();
		std::vector<float> small((size_t)pw * ph);
		for (size_t i = 0; i < small.size(); i++) {
			float a = pha[i];
			if (mc > 0.f)
				a = std::clamp((a - 0.5f) * (1.f + 3.f * mc) + 0.5f, 0.f, 1.f);
			a = std::clamp(a, 0.f, 1.f);
			if (ag != 1.0) a = powf(a, (float)ag);
			small[i] = a;
		}
		apply_focus_lock(f, small, pw, ph);
		// media BGR del sujeto sobre los buffers pequenos ya existentes (barato).
		// Alfa continuo como peso: mas estable que un umbral duro con el pelo.
		if (pw == mw && ph == mh) {
			double sr = 0, sg = 0, sb = 0, sa = 0;
			const size_t plane = (size_t)mw * mh;
			for (size_t i = 0; i < small.size(); i++) {
				float a = small[i];
				sa += a;
				sr += src[i] * a;              // plano 0 = R
				sg += src[plane + i] * a;      // plano 1 = G
				sb += src[2 * plane + i] * a;  // plano 2 = B
			}
			if (sa > 0) {
				fg_mean[0] = (float)(sb / sa);
				fg_mean[1] = (float)(sg / sa);
				fg_mean[2] = (float)(sr / sa);
			}
			*fg_weight = (float)(sa / (double)plane);
		}
		box_blur_alpha(small, pw, ph, f->mask_feather.load());
		out.resize((size_t)W * H);
		resize_alpha(small.data(), pw, ph, out.data(), W, H);
		f->rec.clear();
		int rec0 = want_fgr ? 2 : 1;
		for (int i = 0; i < 4; i++) f->rec.push_back(std::move(outs[rec0 + i]));
	} catch (const std::exception &e) {
		blog(LOG_ERROR, "[obs-ai-matting] run: %s", e.what());
		reset_states(f);
		f->fgr_small.clear();
		f->fgr_w = f->fgr_h = 0;
		out.clear();
	}
}

static void worker_loop(am_filter *f)
{
	std::vector<uint8_t> local; int W, H; uint64_t ts;
	while (!f->stop.load()) {
		{
			std::unique_lock<std::mutex> lk(f->in_mtx);
			f->in_cv.wait(lk, [&]{ return f->in_new || f->stop.load(); });
			if (f->stop.load()) break;
			// Si el render dejo varios frames pendientes mientras inferiamos,
			// nos quedamos con el mas reciente (bajo el mismo lock, sin esperar).
			while (f->in_new) {
				local = f->in_bgra; W = f->in_w; H = f->in_h; ts = f->in_ts;
				f->in_new = false;
			}
		}
		uint64_t t0 = f->stats_on ? os_gettime_ns() : 0;
		std::vector<float> alpha;
		float fg_mean[3] = {0, 0, 0}, fg_weight = 0;
		run_matting(f, local.data(), W, H, alpha, fg_mean, &fg_weight);
		if (!alpha.empty()) {
			std::lock_guard<std::mutex> lk(f->out_mtx);
			f->out_alpha = std::move(alpha);
			f->out_bgra = std::move(local);
			f->out_w = W; f->out_h = H;
			f->out_ts = ts;
			for (int c = 0; c < 3; c++) f->out_fg_mean[c] = fg_mean[c];
			f->out_fg_valid = fg_weight > 0.02f;  // <2% de sujeto -> invalido
			if (f->use_fgr.load()) {
				f->out_fgr = f->fgr_small;         // vacio si fallo la inferencia
				f->out_fgr_w = f->fgr_w;
				f->out_fgr_h = f->fgr_h;
			}
			if (f->stats_on) { f->st_infer_ns += os_gettime_ns() - t0; f->st_infer_n++; }
		} else if (f->use_fgr.load()) {
			std::lock_guard<std::mutex> lk(f->out_mtx);
			f->out_fgr.clear();
			f->out_fgr_w = f->out_fgr_h = 0;
		}
	}
}

static void box_blur_bgra(const uint8_t *in, uint8_t *out, int W, int H, int radius);

static void stop_worker(am_filter *f)
{
	if (f->worker.joinable()) {
		f->stop = true;
		f->in_cv.notify_all();
		f->worker.join();
	}
	f->stop = false;
}

static void start_worker(am_filter *f)
{
	f->stop = false;
	f->worker = std::thread(worker_loop, f);
}

// ---------- igualar luz con el fondo ----------

// bg_mtx debe estar tomado. Suelta la referencia debil y balancea el inc_showing.
static void release_bg_source(am_filter *f)
{
	if (f->bg_weak) {
		obs_source_t *s = obs_weak_source_get_source(f->bg_weak);
		if (s) { obs_source_dec_showing(s); obs_source_release(s); }
		obs_weak_source_release(f->bg_weak);
		f->bg_weak = nullptr;
	}
}

// Devuelve referencia fuerte a la fuente de fondo (el caller libera) o nullptr.
// Resolucion perezosa por nombre con reintentos: cubre el orden de carga de OBS
// (la fuente puede no existir aun al crear el filtro) y borrado/recreado en vivo.
static obs_source_t *acquire_bg_source(am_filter *f)
{
	std::lock_guard<std::mutex> lk(f->bg_mtx);
	if (f->bg_name.empty()) return nullptr;
	if (f->bg_weak) {
		obs_source_t *s = obs_weak_source_get_source(f->bg_weak);
		if (s) return s;
		obs_weak_source_release(f->bg_weak);  // la fuente murio
		f->bg_weak = nullptr;
		blog(LOG_INFO, "[obs-ai-matting] fuente de fondo perdida: %s", f->bg_name.c_str());
	}
	if (f->bg_retry-- > 0) return nullptr;  // no martillar la busqueda por nombre
	f->bg_retry = 4;                        // ~1 s (se llama cada 15 frames)
	obs_source_t *s = obs_get_source_by_name(f->bg_name.c_str());
	if (!s) return nullptr;
	obs_source_inc_showing(s);  // que actualice video aunque no este visible
	f->bg_weak = obs_source_get_weak_source(s);
	blog(LOG_INFO, "[obs-ai-matting] fuente de fondo enganchada: %s", f->bg_name.c_str());
	return s;
}

// Renderiza la fuente de fondo a BG_W x BG_H (downscale en GPU) y saca su media
// BGR ponderada por alfa. Corre en el hilo grafico, cada pocos frames.
static void sample_background(am_filter *f)
{
	obs_source_t *bg = acquire_bg_source(f);
	if (!bg) {
		if (++f->bg_miss >= 3) f->bg_valid = false;
		return;
	}
	// defensa extra: nunca la propia cadena del filtro
	if (bg == obs_filter_get_parent(f->context) || bg == obs_filter_get_target(f->context)) {
		obs_source_release(bg);
		f->bg_valid = false;
		return;
	}
	uint32_t sw = obs_source_get_width(bg), sh = obs_source_get_height(bg);
	if (!sw || !sh) { obs_source_release(bg); return; }  // conserva la ultima media

	// Si el fondo es una escena que contiene esta camara, OBS reentra en
	// am_render; el guard rendering_bg hace que la camara no aporte nada ->
	// la media es exactamente "la escena sin el sujeto".
	f->rendering_bg = true;
	gs_texrender_reset(f->bg_texrender);
	if (gs_texrender_begin(f->bg_texrender, BG_W, BG_H)) {
		struct vec4 clr; vec4_zero(&clr);
		gs_clear(GS_CLEAR_COLOR, &clr, 0.0f, 0);
		gs_ortho(0.0f, (float)sw, 0.0f, (float)sh, -100.0f, 100.0f);
		gs_blend_state_push();
		gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
		obs_source_video_render(bg);
		gs_blend_state_pop();
		gs_texrender_end(f->bg_texrender);
	}
	f->rendering_bg = false;
	obs_source_release(bg);

	gs_stage_texture(f->bg_stage, gs_texrender_get_texture(f->bg_texrender));
	uint8_t *map = nullptr; uint32_t ls = 0;
	if (!gs_stagesurface_map(f->bg_stage, &map, &ls)) return;
	double sum[3] = {0, 0, 0}, suma = 0;
	for (int y = 0; y < BG_H; y++) {
		const uint8_t *row = map + (size_t)y * ls;
		for (int x = 0; x < BG_W; x++) {
			sum[0] += row[x*4+0] / 255.0;
			sum[1] += row[x*4+1] / 255.0;
			sum[2] += row[x*4+2] / 255.0;
			suma   += row[x*4+3] / 255.0;
		}
	}
	gs_stagesurface_unmap(f->bg_stage);
	if (suma < 0.02 * BG_W * BG_H) { f->bg_valid = false; return; }  // fondo vacio
	for (int c = 0; c < 3; c++)
		f->bg_mean[c] = (float)(sum[c] / suma);  // exacto para premultiplicado
	f->bg_valid = true;
	f->bg_miss = 0;
	if ((f->frame_idx % 300) == 0)
		blog(LOG_DEBUG, "[obs-ai-matting] bg_mean B=%.3f G=%.3f R=%.3f",
		     f->bg_mean[0], f->bg_mean[1], f->bg_mean[2]);
}

// Calcula las ganancias objetivo (exposicion parcial + balance de blancos sutil),
// las suaviza con EMA y hornea las LUTs por canal solo si cambiaron.
static void update_auto_gains(am_filter *f, const float fg_mean[3], bool fg_valid)
{
	// Intervalo >1: solo recalcula ganancias cada N frames. Las LUTs ya horneadas
	// se siguen aplicando en am_render cada frame. Con intervalo 1 es identico.
	int interval = std::clamp(f->match_interval.load(), 1, 30);
	if (++f->match_tick < (uint32_t)interval) return;
	f->match_tick = 0;

	float target[3] = {1.f, 1.f, 1.f};
	if (f->auto_match.load() && f->mode.load() == 0 && f->bg_valid && fg_valid) {
		auto luma = [](const float m[3]) {  // Rec.709 sobre BGR, gamma-space
			return std::max(0.0722f*m[0] + 0.7152f*m[1] + 0.2126f*m[2], 0.02f);
		};
		float Yf = luma(fg_mean), Yb = luma(f->bg_mean);
		float st = (float)f->match_strength.load();
		// exposicion PARCIAL (k=0.55): el sujeto queda algo mas iluminado que
		// el fondo (convencion de retrato); clamp estrecho para que un fondo
		// negro no hunda al sujeto hasta lo ilegible.
		float e = std::clamp(powf(Yb / Yf, 0.55f), 0.70f, 1.40f);
		for (int c = 0; c < 3; c++) {
			// balance de blancos: acercar la cromaticidad; el clamp hace
			// que un fondo de color saturado insinue, no tina.
			float r = std::clamp((f->bg_mean[c] / Yb) /
					     std::max(fg_mean[c] / Yf, 0.02f), 0.75f, 1.33f);
			target[c] = std::clamp(1.f + st * (e * r - 1.f), 0.5f,
			                       (float)f->match_max_gain.load());
		}
	}
	// si esta apagado / falta info, target = identidad -> decaimiento suave
	bool dirty = false;
	float spd = (float)f->match_speed.load();
	for (int c = 0; c < 3; c++) {
		f->auto_gain[c] += spd * (target[c] - f->auto_gain[c]);  // ~0.5-1 s
		if (fabsf(f->auto_gain[c] - f->baked_gain[c]) > 0.002f) dirty = true;
	}
	if (!dirty) return;  // LUTs congeladas en reposo -> cero shimmer
	for (int c = 0; c < 3; c++) {
		f->baked_gain[c] = f->auto_gain[c];
		for (int i = 0; i < 256; i++)
			f->auto_lut[c][i] = (uint8_t)std::clamp(lround(i * f->auto_gain[c]), 0L, 255L);
	}
	if ((f->frame_idx % 300) == 0)
		blog(LOG_DEBUG, "[obs-ai-matting] auto_gain B=%.3f G=%.3f R=%.3f",
		     f->auto_gain[0], f->auto_gain[1], f->auto_gain[2]);
}

// ---------- OBS ----------
static const char *am_get_name(void *) { return obs_module_text("FilterName"); }

static void am_update(void *data, obs_data_t *s)
{
	auto *f = static_cast<am_filter *>(data);
	f->mode = (int)obs_data_get_int(s, "mode");
	f->blur = obs_data_get_double(s, "blur");
	f->alpha_gamma = obs_data_get_double(s, "alpha_gamma");
	f->matte_long = std::clamp((int)obs_data_get_int(s, "quality"), 256, 1440);
	f->detail_ratio = (int)obs_data_get_int(s, "detail_ratio");
	f->detail_auto = obs_data_get_bool(s, "detail_auto");
	f->use_fgr = obs_data_get_bool(s, "use_fgr");
	f->memory_reset_sec = (int)obs_data_get_int(s, "memory_reset_sec");
	f->latency_mode = (int)obs_data_get_int(s, "latency_mode");
	f->mask_contrast = obs_data_get_double(s, "mask_contrast");
	f->mask_feather = (int)obs_data_get_int(s, "mask_feather");

	bool focus = obs_data_get_bool(s, "focus_enabled");
	int fx = (int)obs_data_get_int(s, "focus_x");
	int fy = (int)obs_data_get_int(s, "focus_y");
	f->focus_margin = (int)obs_data_get_int(s, "focus_margin");
	f->focus_enabled = focus;
	f->focus_x = fx;
	f->focus_y = fy;
	if (focus != f->last_focus || fx != f->last_fx || fy != f->last_fy) {
		f->last_focus = focus; f->last_fx = fx; f->last_fy = fy;
		f->focus_version++;   // worker re-seeka desde el nuevo punto
	}

	rebuild_lut(f, obs_data_get_double(s, "gain"), obs_data_get_double(s, "gamma"));

	f->auto_match = obs_data_get_bool(s, "auto_match");
	f->match_strength = obs_data_get_double(s, "match_strength");
	f->match_speed = obs_data_get_double(s, "match_speed");
	f->match_max_gain = obs_data_get_double(s, "match_max_gain");
	f->match_interval = (int)obs_data_get_int(s, "match_interval");
	const char *bn = obs_data_get_string(s, "bg_source");
	{
		std::lock_guard<std::mutex> lk(f->bg_mtx);
		if (f->bg_name != (bn ? bn : "")) {
			release_bg_source(f);
			f->bg_name = bn ? bn : "";
			f->bg_retry = 0;  // resolver ya en el proximo muestreo
		}
	}

	// recarga el modelo si cambió la ruta (también es la carga inicial)
	std::string np = resolve_model_path(s);
	if (np != f->model_path) {
		stop_worker(f);
		f->model_path = np;
		ort_init(f);
		if (f->ort_ok) start_worker(f);
	}
}

static void *am_create(obs_data_t *s, obs_source_t *src)
{
	auto *f = new am_filter();
	f->context = src;
	if (const char *sv = getenv("OBS_AI_MATTING_STATS")) f->stats_on = (*sv && *sv != '0');
	if (f->stats_on) blog(LOG_INFO, "[obs-ai-matting] stats ON");
	for (int i = 0; i < 256; i++) f->lut[i] = (uint8_t)i;
	for (int c = 0; c < 3; c++)
		for (int i = 0; i < 256; i++) f->auto_lut[c][i] = (uint8_t)i;
	obs_enter_graphics();
	f->texrender = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	f->bg_texrender = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	f->bg_stage = gs_stagesurface_create(BG_W, BG_H, GS_BGRA);
	obs_leave_graphics();
	am_update(f, s);   // carga modelo + arranca worker
	return f;
}

static void am_destroy(void *data)
{
	auto *f = static_cast<am_filter *>(data);
	f->stop = true;
	f->in_cv.notify_all();
	if (f->worker.joinable()) f->worker.join();
	{
		std::lock_guard<std::mutex> lk(f->bg_mtx);
		release_bg_source(f);
	}
	obs_enter_graphics();
	if (f->texrender) gs_texrender_destroy(f->texrender);
	if (f->bg_texrender) gs_texrender_destroy(f->bg_texrender);
	if (f->stage) gs_stagesurface_destroy(f->stage);
	if (f->bg_stage) gs_stagesurface_destroy(f->bg_stage);
	if (f->out_tex) gs_texture_destroy(f->out_tex);
	obs_leave_graphics();
	f->binding.reset();  // referencia a la sesion, antes de borrarla
	delete f->session;
	delete f->env;
	delete f;
}

static void am_render(void *data, gs_effect_t *)
{
	auto *f = static_cast<am_filter *>(data);
	// Reentrado via escena-como-fondo (sample_background renderiza una escena
	// que contiene esta camara): no aportar nada, asi el muestreo del fondo
	// mide exactamente "la escena sin el sujeto".
	if (f->rendering_bg) return;
	const uint64_t t_render0 = os_gettime_ns();
	obs_source_t *target = obs_filter_get_target(f->context);
	if (!target) { obs_source_skip_video_filter(f->context); return; }
	uint32_t w = obs_source_get_base_width(target);
	uint32_t h = obs_source_get_base_height(target);
	if (!w || !h || !f->ort_ok) { obs_source_skip_video_filter(f->context); return; }

	if (w != f->width || h != f->height || !f->stage) {
		f->width = w; f->height = h;
		if (f->stage) gs_stagesurface_destroy(f->stage);
		f->stage = gs_stagesurface_create(w, h, GS_BGRA);
		if (f->out_tex) gs_texture_destroy(f->out_tex);
		f->out_tex = gs_texture_create(w, h, GS_BGRA, 1, nullptr, GS_DYNAMIC);
		f->bgra.assign((size_t)w * h * 4, 0);
	}

	// 0) muestrea el fondo elegido (igualar luz); antes del texrender principal
	// para no anidar texrenders
	f->frame_idx++;
	if (f->auto_match.load() && f->mode.load() == 0 && (f->frame_idx % 15) == 0)
		sample_background(f);

	// 1) render input -> texrender
	gs_texrender_reset(f->texrender);
	if (!gs_texrender_begin(f->texrender, w, h)) { obs_source_skip_video_filter(f->context); return; }
	struct vec4 clr; vec4_zero(&clr);
	gs_clear(GS_CLEAR_COLOR, &clr, 0.0f, 0);
	gs_ortho(0.0f, (float)w, 0.0f, (float)h, -100.0f, 100.0f);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	obs_source_video_render(target);
	gs_blend_state_pop();
	gs_texrender_end(f->texrender);

	// 2) stage -> CPU BGRA + aplica brillo (LUT)
	gs_stage_texture(f->stage, gs_texrender_get_texture(f->texrender));
	uint8_t *map = nullptr; uint32_t linesize = 0;
	if (gs_stagesurface_map(f->stage, &map, &linesize)) {
		for (uint32_t y = 0; y < h; y++) {
			const uint8_t *srow = map + (size_t)y * linesize;
			uint8_t *drow = &f->bgra[(size_t)y * w * 4];
			for (uint32_t x = 0; x < w; x++) {
				drow[x*4+0] = f->lut[srow[x*4+0]];
				drow[x*4+1] = f->lut[srow[x*4+1]];
				drow[x*4+2] = f->lut[srow[x*4+2]];
				drow[x*4+3] = srow[x*4+3];
			}
		}
		gs_stagesurface_unmap(f->stage);
	}

	// 3) entrega frame al worker (no bloquea)
	{
		std::lock_guard<std::mutex> lk(f->in_mtx);
		f->in_bgra = f->bgra; f->in_w = w; f->in_h = h; f->in_new = true;
		f->in_ts = t_render0;
	}
	f->in_cv.notify_one();
	if (f->stats_on) f->st_deliver_n++;

	// 4) toma juntos el último alpha y el frame que produjo ese alpha. Usar la
	// máscara anterior sobre el frame actual causaba el rastro al moverse.
	std::vector<float> alpha;
	std::vector<uint8_t> render_bgra;
	std::vector<float> render_fgr;
	int render_fgr_w = 0, render_fgr_h = 0;
	const bool use_fgr = f->use_fgr.load();
	float fg_mean[3] = {0, 0, 0};
	bool fg_valid = false;
	uint64_t frame_ts = 0;
	uint64_t infer_ns = 0; uint32_t infer_n = 0;
	{
		std::lock_guard<std::mutex> lk(f->out_mtx);
		if (f->out_w == (int)w && f->out_h == (int)h && !f->out_alpha.empty() &&
		    f->out_bgra.size() == (size_t)w * h * 4) {
			alpha = f->out_alpha;
			if (f->latency_mode.load() == 1 &&
			    f->bgra.size() == (size_t)w * h * 4)
				render_bgra = f->bgra;  // frame actual: menos retardo, posible smear
			else
				render_bgra = f->out_bgra;
			frame_ts = f->out_ts;
		}
		if (use_fgr) {
			render_fgr = f->out_fgr;
			render_fgr_w = f->out_fgr_w;
			render_fgr_h = f->out_fgr_h;
		}
		for (int c = 0; c < 3; c++) fg_mean[c] = f->out_fg_mean[c];
		fg_valid = f->out_fg_valid;
		if (f->stats_on) {   // vacia los acumuladores del worker (los suma el render)
			infer_ns = f->st_infer_ns; infer_n = f->st_infer_n;
			f->st_infer_ns = 0; f->st_infer_n = 0;
		}
	}
	// edad del frame que estamos por mostrar = latencia real del filtro
	if (f->stats_on) {
		if (frame_ts) { f->st_age_ns += t_render0 - frame_ts; f->st_age_n++; }
		f->st_infer_acc_ns += infer_ns; f->st_infer_acc_n += infer_n;
	}
	if (alpha.empty()) { obs_source_skip_video_filter(f->context); return; } // aún sin máscara

	// Color del modelo a resolucion completa; solo se usa si hay un buffer
	// coherente con el frame inferido. Con use_fgr off todo esto se omite.
	const bool fgr_ok = use_fgr && !render_fgr.empty() && render_fgr_w > 0 &&
	                    render_fgr_h > 0 &&
	                    render_fgr.size() == (size_t)3 * render_fgr_w * render_fgr_h;
	std::vector<float> fgr_full;
	if (fgr_ok) {
		fgr_full.resize((size_t)3 * w * h);
		resize_planes_bgr(render_fgr.data(), render_fgr_w, render_fgr_h,
		                  fgr_full.data(), (int)w, (int)h);
	}

	// 4b) ganancias del auto-match (EMA + LUTs por canal; identidad si off)
	update_auto_gains(f, fg_mean, fg_valid);

	// 5) compón
	std::vector<uint8_t> outbuf((size_t)w * h * 4);
	int mode = f->mode.load();
	if (mode == 1) {
		std::vector<uint8_t> blurred((size_t)w * h * 4);
		box_blur_bgra(render_bgra.data(), blurred.data(), w, h, std::max(1, (int)f->blur.load()));
		for (size_t i = 0; i < (size_t)w * h; i++) {
			float a = alpha[i];
			for (int c = 0; c < 3; c++) {
				float fg = fgr_ok ? fgr_full[(size_t)c * w * h + i]
				                  : render_bgra[i*4+c];
				float bg = blurred[i*4+c];
				outbuf[i*4+c] = (uint8_t)std::clamp(bg + (fg-bg)*a, 0.f, 255.f);
			}
			outbuf[i*4+3] = 255;
		}
	} else {
		// auto_lut = ganancias del match por canal (identidad si esta off,
		// misma rama y coste). render_bgra es post-LUT-manual, pre-auto ->
		// las stats del fg no ven este ajuste (sin bucle de realimentacion).
		const uint8_t *lb = f->auto_lut[0], *lg = f->auto_lut[1], *lr = f->auto_lut[2];
		const size_t plane = (size_t)w * h;
		for (size_t i = 0; i < (size_t)w * h; i++) {
			float a = alpha[i];
			// Con use_fgr off, b/g/r son exactamente render_bgra como antes.
			uint8_t b = fgr_ok ? (uint8_t)std::clamp(fgr_full[i], 0.f, 255.f)
			                   : render_bgra[i*4+0];
			uint8_t g = fgr_ok ? (uint8_t)std::clamp(fgr_full[plane + i], 0.f, 255.f)
			                   : render_bgra[i*4+1];
			uint8_t r = fgr_ok ? (uint8_t)std::clamp(fgr_full[2*plane + i], 0.f, 255.f)
			                   : render_bgra[i*4+2];
			outbuf[i*4+0] = (uint8_t)std::clamp(lb[b]*a, 0.f, 255.f);
			outbuf[i*4+1] = (uint8_t)std::clamp(lg[g]*a, 0.f, 255.f);
			outbuf[i*4+2] = (uint8_t)std::clamp(lr[r]*a, 0.f, 255.f);
			outbuf[i*4+3] = (uint8_t)std::clamp(a*255.f, 0.f, 255.f);
		}
	}

	// 6) sube y dibuja
	gs_texture_set_image(f->out_tex, outbuf.data(), w * 4, false);
	gs_effect_t *def = obs_get_base_effect(mode == 1 ? OBS_EFFECT_DEFAULT
							 : OBS_EFFECT_PREMULTIPLIED_ALPHA);
	gs_eparam_t *image = gs_effect_get_param_by_name(def, "image");
	gs_effect_set_texture(image, f->out_tex);
	while (gs_effect_loop(def, "Draw"))
		gs_draw_sprite(f->out_tex, 0, w, h);

	// 7) stats (OBS_AI_MATTING_STATS=1). "edad" es la latencia que se percibe:
	// el render compone el frame que produjo el alpha, no el recien capturado.
	if (!f->stats_on) return;
	f->st_render_ns += os_gettime_ns() - t_render0;
	f->st_render_n++;
	if (!f->st_last_log) f->st_last_log = t_render0;
	uint64_t span = t_render0 - f->st_last_log;
	if (span >= 2000000000ULL) {
		double s = span / 1e9;
		blog(LOG_INFO, "[obs-ai-matting] stats %ux%u | age %.1f ms | infer %.1f ms "
		     "(%.0f/s) | render %.2f ms (%.0f/s) | delivered %.0f/s",
		     w, h,
		     f->st_age_n ? f->st_age_ns / 1e6 / f->st_age_n : 0.0,
		     f->st_infer_acc_n ? f->st_infer_acc_ns / 1e6 / f->st_infer_acc_n : 0.0,
		     f->st_infer_acc_n / s,
		     f->st_render_n ? f->st_render_ns / 1e6 / f->st_render_n : 0.0,
		     f->st_render_n / s, f->st_deliver_n / s);
		f->st_age_ns = f->st_render_ns = f->st_infer_acc_ns = 0;
		f->st_age_n = f->st_render_n = f->st_infer_acc_n = f->st_deliver_n = 0;
		f->st_last_log = t_render0;
	}
}

static void box_blur_bgra(const uint8_t *in, uint8_t *out, int W, int H, int radius)
{
	int r = std::max(1, radius / 3);
	std::vector<float> tmp((size_t)W * H * 3);
	for (int y = 0; y < H; y++)
		for (int c = 0; c < 3; c++) {
			float acc = 0; int cnt = 0;
			for (int x = -r; x <= r; x++) { acc += in[((size_t)y*W+std::clamp(x,0,W-1))*4+c]; cnt++; }
			for (int x = 0; x < W; x++) {
				tmp[((size_t)y*W+x)*3+c] = acc / cnt;
				acc += in[((size_t)y*W+std::clamp(x+r+1,0,W-1))*4+c]
				     - in[((size_t)y*W+std::clamp(x-r,0,W-1))*4+c];
			}
		}
	for (int x = 0; x < W; x++)
		for (int c = 0; c < 3; c++) {
			float acc = 0; int cnt = 0;
			for (int y = -r; y <= r; y++) { acc += tmp[((size_t)std::clamp(y,0,H-1)*W+x)*3+c]; cnt++; }
			for (int y = 0; y < H; y++) {
				out[((size_t)y*W+x)*4+c] = (uint8_t)std::clamp(acc / cnt, 0.f, 255.f);
				acc += tmp[((size_t)std::clamp(y+r+1,0,H-1)*W+x)*3+c]
				     - tmp[((size_t)std::clamp(y-r,0,H-1)*W+x)*3+c];
			}
		}
}

struct bg_enum_ctx {
	obs_property_t *list;
	obs_source_t *parent, *target;
};

static bool add_bg_source(void *param, obs_source_t *src)
{
	auto *ctx = static_cast<bg_enum_ctx *>(param);
	if (src == ctx->parent || src == ctx->target) return true;
	if (!(obs_source_get_output_flags(src) & OBS_SOURCE_VIDEO)) return true;
	const char *name = obs_source_get_name(src);
	if (name && *name) obs_property_list_add_string(ctx->list, name, name);
	return true;
}

static bool am_mode_changed(obs_properties_t *props, obs_property_t *, obs_data_t *s)
{
	// el auto-match solo tiene sentido en modo transparente (en blur el fondo
	// es la propia camara desenfocada: ya es coherente por definicion)
	bool transp = obs_data_get_int(s, "mode") == 0;
	obs_property_set_visible(obs_properties_get(props, "auto_match"), transp);
	obs_property_set_visible(obs_properties_get(props, "bg_source"), transp);
	obs_property_set_visible(obs_properties_get(props, "match_strength"), transp);
	return true;
}

static bool am_clear_clicked(obs_properties_t *, obs_property_t *, void *data)
{
	auto *f = static_cast<am_filter *>(data);
	if (f && f->context) {
		obs_data_t *s = obs_source_get_settings(f->context);
		if (s) {
			obs_data_set_bool(s, "focus_enabled", false);
			obs_source_update(f->context, s);
			obs_data_release(s);
		}
	}
	return false;
}

static bool am_reset_clicked(obs_properties_t *, obs_property_t *, void *data)
{
	auto *f = static_cast<am_filter *>(data);
	if (f) f->reset_request++;  // el worker lo consume al iniciar la inferencia
	return false;
}

static obs_properties_t *am_props(void *data)
{
	auto *f = static_cast<am_filter *>(data);
	obs_properties_t *p = obs_properties_create();
	obs_property_t *m = obs_properties_add_list(p, "mode", obs_module_text("Mode"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(m, obs_module_text("Mode.Transparent"), 0);
	obs_property_list_add_int(m, obs_module_text("Mode.Blur"), 1);
	obs_property_set_modified_callback(m, am_mode_changed);
	obs_properties_add_float_slider(p, "blur", obs_module_text("BlurStrength"), 4, 60, 1);
	obs_property_t *lm = obs_properties_add_list(p, "latency_mode", obs_module_text("LatencyMode"),
			OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(lm, obs_module_text("LatencyMode.Stable"), 0);
	obs_property_list_add_int(lm, obs_module_text("LatencyMode.LowLatency"), 1);
	// igualar luz con el fondo (solo modo transparente)
	obs_properties_add_bool(p, "auto_match", obs_module_text("AutoMatch"));
	obs_property_t *bl = obs_properties_add_list(p, "bg_source", obs_module_text("BgSource"),
			OBS_COMBO_TYPE_EDITABLE, OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(bl, obs_module_text("BgSource.None"), "");
	bg_enum_ctx ctx = {bl, f ? obs_filter_get_parent(f->context) : nullptr,
			       f ? obs_filter_get_target(f->context) : nullptr};
	obs_enum_scenes(add_bg_source, &ctx);   // las escenas no salen por enum_sources
	obs_enum_sources(add_bg_source, &ctx);
	obs_properties_add_float_slider(p, "match_strength", obs_module_text("MatchStrength"), 0.0, 1.0, 0.05);
	obs_properties_add_float_slider(p, "match_speed", obs_module_text("MatchSpeed"), 0.005, 0.2, 0.005);
	obs_properties_add_float_slider(p, "match_max_gain", obs_module_text("MatchMaxGain"), 1.0, 2.0, 0.05);
	obs_properties_add_int_slider(p, "match_interval", obs_module_text("MatchInterval"), 1, 30, 1);
	obs_properties_add_float_slider(p, "gain", obs_module_text("Gain"), 0.5, 4.0, 0.05);
	obs_properties_add_float_slider(p, "gamma", obs_module_text("Gamma"), 0.4, 1.6, 0.05);
	obs_properties_add_float_slider(p, "alpha_gamma", obs_module_text("AlphaGamma"), 0.3, 2.0, 0.05);
	obs_properties_add_float_slider(p, "mask_contrast", obs_module_text("MaskContrast"), 0.0, 1.0, 0.05);
	obs_properties_add_int_slider(p, "mask_feather", obs_module_text("MaskFeather"), 0, 4, 1);
	obs_properties_add_int_slider(p, "quality", obs_module_text("Quality"), 256, 1440, 16);
	obs_properties_add_int_slider(p, "detail_ratio", obs_module_text("Detail"), 25, 100, 1);
	obs_properties_add_bool(p, "detail_auto", obs_module_text("DetailAuto"));
	obs_properties_add_bool(p, "use_fgr", obs_module_text("UseFgr"));
	obs_properties_add_int_slider(p, "memory_reset_sec", obs_module_text("MemoryResetSec"), 0, 300, 5);
	obs_properties_add_button2(p, "memory_reset_now", obs_module_text("MemoryResetNow"),
				   am_reset_clicked, f);
	obs_properties_add_bool(p, "focus_enabled", obs_module_text("FocusEnabled"));
	obs_properties_add_int_slider(p, "focus_x", obs_module_text("FocusX"), 0, 100, 1);
	obs_properties_add_int_slider(p, "focus_y", obs_module_text("FocusY"), 0, 100, 1);
	obs_properties_add_int_slider(p, "focus_margin", obs_module_text("FocusMargin"), 1, 24, 1);
	// add_button2 (no obsoleto) pasa f como 'priv': add_button pasaria el property.
	obs_properties_add_button2(p, "focus_clear", obs_module_text("FocusClear"), am_clear_clicked, f);
	obs_properties_add_path(p, "model_path", obs_module_text("ModelPath"), OBS_PATH_FILE,
				obs_module_text("ModelFilter"), nullptr);
	return p;
}

static void am_defaults(obs_data_t *s)
{
	obs_data_set_default_int(s, "mode", 0);
	obs_data_set_default_double(s, "blur", 22);
	obs_data_set_default_double(s, "gain", 1.0);
	obs_data_set_default_double(s, "gamma", 1.0);
	obs_data_set_default_double(s, "alpha_gamma", 1.0);
	obs_data_set_default_int(s, "quality", 720);
	obs_data_set_default_int(s, "detail_ratio", 100);
	obs_data_set_default_bool(s, "detail_auto", false);
	obs_data_set_default_bool(s, "use_fgr", false);
	obs_data_set_default_int(s, "memory_reset_sec", 0);
	obs_data_set_default_int(s, "latency_mode", 0);
	obs_data_set_default_bool(s, "auto_match", false);
	obs_data_set_default_string(s, "bg_source", "");
	obs_data_set_default_double(s, "match_strength", 0.7);
	obs_data_set_default_double(s, "match_speed", 0.04);
	obs_data_set_default_double(s, "match_max_gain", 2.0);
	obs_data_set_default_int(s, "match_interval", 1);
	obs_data_set_default_double(s, "mask_contrast", 0.0);
	obs_data_set_default_int(s, "mask_feather", 0);
	obs_data_set_default_bool(s, "focus_enabled", false);
	obs_data_set_default_int(s, "focus_x", 50);
	obs_data_set_default_int(s, "focus_y", 50);
	obs_data_set_default_int(s, "focus_margin", 8);
}

static struct obs_source_info am_info = {};

bool obs_module_load(void)
{
	am_info.id = "obs_ai_matting";
	am_info.type = OBS_SOURCE_TYPE_FILTER;
	am_info.output_flags = OBS_SOURCE_VIDEO;
	am_info.get_name = am_get_name;
	am_info.create = am_create;
	am_info.destroy = am_destroy;
	am_info.video_render = am_render;
	am_info.update = am_update;
	am_info.get_properties = am_props;
	am_info.get_defaults = am_defaults;
	obs_register_source(&am_info);
	blog(LOG_INFO, "[obs-ai-matting] cargado");
	return true;
}
