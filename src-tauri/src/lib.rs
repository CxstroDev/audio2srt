use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use futures_util::StreamExt;
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

struct AppState {
    audio_path: Mutex<Option<String>>,
    selected_model: Mutex<String>,
}

#[derive(Clone, Serialize)]
struct ProgressPayload {
    stage: String,
    percent: f64,
    message: String,
}

fn model_filename(model: &str) -> &'static str {
    match model {
        "base" => "ggml-base.bin",
        "small" => "ggml-small.bin",
        "medium" => "ggml-medium.bin",
        "large-v3-turbo" => "ggml-large-v3-turbo.bin",
        _ => "ggml-base.bin",
    }
}

fn model_url(model: &str) -> String {
    format!(
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{}",
        model_filename(model)
    )
}

async fn ensure_model(app: &AppHandle, model: &str) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| e.to_string())?
        .join("models");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let dest = dir.join(model_filename(model));
    if dest.exists() {
        return Ok(dest);
    }

    let client = reqwest::Client::builder()
        .user_agent("audio2srt/0.1")
        .build()
        .map_err(|e| e.to_string())?;

    let resp = client
        .get(model_url(model))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("Error descargando modelo: HTTP {}", resp.status()));
    }
    let total = resp.content_length().unwrap_or(0);
    let mut file = tokio::fs::File::create(&dest).await.map_err(|e| e.to_string())?;
    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = 0;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| e.to_string())?;
        tokio::io::AsyncWriteExt::write_all(&mut file, &chunk)
            .await
            .map_err(|e| e.to_string())?;
        downloaded += chunk.len() as u64;
        let pct = if total > 0 {
            (downloaded as f64 / total as f64) * 100.0
        } else {
            0.0
        };
        let _ = app.emit(
            "progress",
            ProgressPayload {
                stage: "download".into(),
                percent: pct,
                message: format!("Descargando modelo «{}»… {:.1}%", model, pct),
            },
        );
    }
    Ok(dest)
}

fn convert_mp3_to_wav(audio_path: &str, wav_path: &Path) -> Result<(), String> {
    let status = Command::new("ffmpeg")
        .args(["-y", "-i", audio_path, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"])
        .arg(wav_path)
        .status()
        .map_err(|e| format!("No se pudo ejecutar ffmpeg (¿está en PATH?): {}", e))?;
    if !status.success() {
        return Err("ffmpeg falló al convertir el audio".into());
    }
    Ok(())
}

fn read_wav_as_f32(wav_path: &Path) -> Result<Vec<f32>, String> {
    let mut reader = hound::WavReader::open(wav_path).map_err(|e| e.to_string())?;
    let spec = reader.spec();
    if spec.sample_rate != 16000 || spec.channels != 1 {
        return Err("WAV no tiene formato 16kHz mono".into());
    }
    let samples: Result<Vec<f32>, _> = reader
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / 32768.0))
        .collect();
    samples.map_err(|e| e.to_string())
}

fn format_ts(centiseconds: i64) -> String {
    let total_ms = centiseconds * 10;
    let h = total_ms / 3_600_000;
    let m = (total_ms % 3_600_000) / 60_000;
    let s = (total_ms % 60_000) / 1000;
    let ms = total_ms % 1000;
    format!("{:02}:{:02}:{:02},{:03}", h, m, s, ms)
}

fn split_text_by_words(text: &str, max_words: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if max_words == 0 || words.len() <= max_words {
        return vec![text.to_string()];
    }
    words.chunks(max_words).map(|c| c.join(" ")).collect()
}

fn transcribe_and_srt(
    wav_path: &Path,
    model_path: &Path,
    max_words_per_line: usize,
) -> Result<String, String> {
    let samples = read_wav_as_f32(wav_path)?;

    let ctx = WhisperContext::new_with_params(
        model_path.to_str().ok_or("Ruta de modelo inválida")?,
        WhisperContextParameters::default(),
    )
    .map_err(|e| format!("Error cargando modelo: {}", e))?;

    let mut state = ctx.create_state().map_err(|e| e.to_string())?;

    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_language(None);
    params.set_translate(false);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);

    state
        .full(params, &samples)
        .map_err(|e| format!("Error en transcripción: {}", e))?;

    let n = state.full_n_segments();
    let mut srt = String::new();
    let mut idx = 0;

    for i in 0..n {
        let Some(seg) = state.get_segment(i) else {
            continue;
        };
        let text = seg.to_str().map_err(|e| e.to_string())?.trim().to_string();
        if text.is_empty() {
            continue;
        }

        let start = seg.start_timestamp();
        let end = seg.end_timestamp();
        let duration = (end - start).max(0);

        let total_words = text.split_whitespace().count().max(1);
        let chunks = split_text_by_words(&text, max_words_per_line);
        let total_chunks = chunks.len();
        let mut cumulative_words = 0usize;
        let mut prev_ts = start;

        for (ci, chunk) in chunks.iter().enumerate() {
            let chunk_words = chunk.split_whitespace().count();
            cumulative_words += chunk_words;
            let next_ts = if ci == total_chunks - 1 {
                end
            } else {
                start + (duration * cumulative_words as i64 / total_words as i64)
            };

            idx += 1;
            srt.push_str(&format!(
                "{}\n{} --> {}\n{}\n\n",
                idx,
                format_ts(prev_ts),
                format_ts(next_ts),
                chunk
            ));
            prev_ts = next_ts;
        }
    }
    Ok(srt)
}

#[tauri::command]
fn select_audio(path: String, state: State<AppState>) -> Result<(), String> {
    *state.audio_path.lock().unwrap() = Some(path);
    Ok(())
}

#[tauri::command]
fn select_model(model: String, state: State<AppState>) -> Result<(), String> {
    *state.selected_model.lock().unwrap() = model;
    Ok(())
}

#[tauri::command]
async fn convert_audio(
    audio_path: String,
    model: String,
    max_words_per_line: usize,
    app: AppHandle,
) -> Result<String, String> {
    let _ = app.emit(
        "progress",
        ProgressPayload {
            stage: "download".into(),
            percent: 0.0,
            message: "Verificando modelo…".into(),
        },
    );
    let model_path = ensure_model(&app, &model).await?;

    let _ = app.emit(
        "progress",
        ProgressPayload {
            stage: "convert".into(),
            percent: 0.0,
            message: "Convirtiendo audio con ffmpeg…".into(),
        },
    );
    let wav_path = std::env::temp_dir().join(format!("audio2srt_{}.wav", std::process::id()));
    let audio_clone = audio_path.clone();
    let wav_clone = wav_path.clone();
    tokio::task::spawn_blocking(move || convert_mp3_to_wav(&audio_clone, &wav_clone))
        .await
        .map_err(|e| e.to_string())??;

    let _ = app.emit(
        "progress",
        ProgressPayload {
            stage: "transcribe".into(),
            percent: 0.0,
            message: "Transcribiendo (esto puede tardar)…".into(),
        },
    );
    let wav_clone = wav_path.clone();
    let model_clone = model_path.clone();
    let srt = tokio::task::spawn_blocking(move || {
        transcribe_and_srt(&wav_clone, &model_clone, max_words_per_line)
    })
    .await
    .map_err(|e| e.to_string())??;

    let _ = app.emit(
        "progress",
        ProgressPayload {
            stage: "transcribe".into(),
            percent: 95.0,
            message: "Generando SRT…".into(),
        },
    );

    let _ = std::fs::remove_file(&wav_path);

    let _ = app.emit(
        "progress",
        ProgressPayload {
            stage: "done".into(),
            percent: 100.0,
            message: "Transcripción lista. Elige dónde guardar el SRT…".into(),
        },
    );

    Ok(srt)
}

#[tauri::command]
fn save_srt(path: String, content: String) -> Result<(), String> {
    std::fs::write(&path, content).map_err(|e| e.to_string())
}

pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState {
            audio_path: Mutex::new(None),
            selected_model: Mutex::new("base".into()),
        })
        .invoke_handler(tauri::generate_handler![
            select_audio,
            select_model,
            convert_audio,
            save_srt
        ])
        .run(tauri::generate_context!())
        .expect("error al iniciar la aplicación");
}