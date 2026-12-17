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

#[derive(Clone, Debug)]
struct WordTiming {
    text: String,
    start: i64,
    end: i64,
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

/// Extrae palabras con timestamps reales desde los tokens de un segmento.
/// Agrupa tokens que forman una misma palabra (los que no empiezan por espacio).
fn extract_words_from_segment(
    seg: &whisper_rs::WhisperSegment,
    n_tokens: i32,
) -> Vec<WordTiming> {
    let mut words: Vec<WordTiming> = Vec::new();
    let mut current_text = String::new();
    let mut current_start: Option<i64> = None;
    let mut current_end: Option<i64> = None;

    for i in 0..n_tokens {
        let Some(token) = seg.get_token(i) else {
            continue;
        };
        let Ok(text) = token.to_str() else {
            continue;
        };
        let data = token.token_data();
        let t0 = data.t0 as i64;
        let t1 = data.t1 as i64;

        let starts_new_word = text.starts_with(' ') || current_text.is_empty();
        if starts_new_word && !current_text.is_empty() {
            words.push(WordTiming {
                text: current_text.trim().to_string(),
                start: current_start.unwrap_or(0),
                end: current_end.unwrap_or(0),
            });
            current_text.clear();
            current_start = None;
        }

        if current_start.is_none() {
            current_start = Some(t0);
        }
        current_end = Some(t1);
        current_text.push_str(text.trim());
    }

    if !current_text.is_empty() {
        words.push(WordTiming {
            text: current_text.trim().to_string(),
            start: current_start.unwrap_or(0),
            end: current_end.unwrap_or(0),
        });
    }

    words
}

fn normalize_word(word: &str) -> String {
    word.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '\'')
        .collect()
}

/// Devuelve pares (índice_guion, índice_transcripcion) para la subsecuencia común más larga.
fn lcs_align(script: &[String], transcript: &[String]) -> Vec<(usize, usize)> {
    let n = script.len();
    let m = transcript.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];

    for i in (0..n).rev() {
        for j in (0..m).rev() {
            if script[i] == transcript[j] {
                dp[i][j] = dp[i + 1][j + 1] + 1;
            } else {
                dp[i][j] = dp[i + 1][j].max(dp[i][j + 1]);
            }
        }
    }

    let mut pairs = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < n && j < m {
        if script[i] == transcript[j] {
            pairs.push((i, j));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    pairs
}

/// Asigna timestamps a cada palabra del guion usando los pares alineados.
/// Las palabras no alineadas se interpolan entre sus vecinas alineadas.
fn align_script_to_timings(
    script_words: &[String],
    transcript_words: &[WordTiming],
) -> Vec<WordTiming> {
    let script_norm: Vec<String> = script_words.iter().map(|w| normalize_word(w)).collect();
    let trans_norm: Vec<String> = transcript_words
        .iter()
        .map(|w| normalize_word(&w.text))
        .collect();

    let pairs = lcs_align(&script_norm, &trans_norm);
    let mut result: Vec<Option<WordTiming>> = vec![None; script_words.len()];

    for &(si, ti) in &pairs {
        let t = &transcript_words[ti];
        result[si] = Some(WordTiming {
            text: script_words[si].clone(),
            start: t.start,
            end: t.end,
        });
    }

    // Interpolar huecos entre palabras alineadas
    let mut i = 0;
    while i < script_words.len() {
        if result[i].is_some() {
            i += 1;
            continue;
        }
        let gap_start = i;
        while i < script_words.len() && result[i].is_none() {
            i += 1;
        }
        let gap_end = i; // exclusivo

        let prev_ts = if gap_start == 0 {
            0
        } else {
            result[gap_start - 1].as_ref().map(|w| w.end).unwrap_or(0)
        };
        let next_ts = if gap_end >= script_words.len() {
            transcript_words.last().map(|w| w.end).unwrap_or(prev_ts)
        } else {
            result[gap_end].as_ref().map(|w| w.start).unwrap_or(prev_ts)
        };

        let count = (gap_end - gap_start).max(1) as i64;
        let span = (next_ts - prev_ts).max(0);
        for k in gap_start..gap_end {
            let offset = ((k - gap_start) as i64 * span) / count;
            let start = prev_ts + offset;
            let end = prev_ts + ((k - gap_start + 1) as i64 * span) / count;
            result[k] = Some(WordTiming {
                text: script_words[k].clone(),
                start,
                end,
            });
        }
    }

    result.into_iter().map(|w| w.unwrap()).collect()
}

/// Construye el SRT a partir de palabras ya con timestamps.
fn srt_from_words(words: &[WordTiming], max_words_per_line: usize) -> String {
    let mut srt = String::new();
    let mut idx = 0;

    let chunk_size = if max_words_per_line == 0 {
        words.len().max(1)
    } else {
        max_words_per_line
    };

    for chunk in words.chunks(chunk_size) {
        if chunk.is_empty() {
            continue;
        }
        idx += 1;
        let start = chunk.first().unwrap().start;
        let end = chunk.last().unwrap().end;
        let text: Vec<String> = chunk.iter().map(|w| w.text.clone()).collect();
        srt.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            idx,
            format_ts(start),
            format_ts(end),
            text.join(" ")
        ));
    }
    srt
}

fn transcribe_and_srt(
    wav_path: &Path,
    model_path: &Path,
    max_words_per_line: usize,
    script: Option<&str>,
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
    params.set_token_timestamps(true); // timestamps por token

    state
        .full(params, &samples)
        .map_err(|e| format!("Error en transcripción: {}", e))?;

    let n = state.full_n_segments();

    // Sin guion: comportamiento anterior (interpolación proporcional dentro de cada segmento)
    if script.is_none() {
        let mut srt = String::new();
        let mut idx = 0;
        for i in 0..n {
            let Some(seg) = state.get_segment(i) else { continue };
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
            let mut cumulative = 0usize;
            let mut prev = start;
            for (ci, chunk) in chunks.iter().enumerate() {
                let cw = chunk.split_whitespace().count();
                cumulative += cw;
                let next = if ci == total_chunks - 1 {
                    end
                } else {
                    start + (duration * cumulative as i64 / total_words as i64)
                };
                idx += 1;
                srt.push_str(&format!(
                    "{}\n{} --> {}\n{}\n\n",
                    idx,
                    format_ts(prev),
                    format_ts(next),
                    chunk
                ));
                prev = next;
            }
        }
        return Ok(srt);
    }

    // Con guion: extraer palabras con timestamps reales y alinear
    let mut transcript_words: Vec<WordTiming> = Vec::new();
    for i in 0..n {
        let Some(seg) = state.get_segment(i) else { continue };
        let n_tokens = seg.n_tokens();
        transcript_words.extend(extract_words_from_segment(&seg, n_tokens));
    }

    let script_words: Vec<String> = script
        .unwrap()
        .split_whitespace()
        .map(|w| w.to_string())
        .collect();

    if script_words.is_empty() {
        return Err("El archivo de guion está vacío".into());
    }

    let aligned = align_script_to_timings(&script_words, &transcript_words);
    Ok(srt_from_words(&aligned, max_words_per_line))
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
    script_path: Option<String>,
    app: AppHandle,
) -> Result<String, String> {
    let script: Option<String> = match script_path {
        Some(p) => Some(
            std::fs::read_to_string(&p)
                .map_err(|e| format!("No se pudo leer el guion: {}", e))?,
        ),
        None => None,
    };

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
    let script_clone = script.clone();
    let srt = tokio::task::spawn_blocking(move || {
        transcribe_and_srt(
            &wav_clone,
            &model_clone,
            max_words_per_line,
            script_clone.as_deref(),
        )
    })
    .await
    .map_err(|e| e.to_string())??;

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