import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open, save } from "@tauri-apps/plugin-dialog";
import "./styles.css";

interface ProgressPayload {
  stage: string;
  percent: number;
  message: string;
}

const audioPathInput = document.getElementById("audio-path") as HTMLInputElement;
const btnAudio = document.getElementById("btn-audio") as HTMLButtonElement;
const modelSelect = document.getElementById("model") as HTMLSelectElement;
const maxWordsInput = document.getElementById("max-words") as HTMLInputElement;
const btnConvert = document.getElementById("btn-convert") as HTMLButtonElement;
const statusEl = document.getElementById("status") as HTMLParagraphElement;
const progressBar = document.getElementById("progress-bar") as HTMLDivElement;

async function init() {
  await listen<ProgressPayload>("progress", (event) => {
    const p = event.payload;
    progressBar.style.width = `${Math.min(100, Math.max(0, p.percent))}%`;
    statusEl.textContent = p.message;
  });
}

btnAudio.addEventListener("click", async () => {
  const selected = await open({
    multiple: false,
    filters: [{ name: "Audio", extensions: ["mp3"] }],
  });
  if (!selected || typeof selected !== "string") return;
  audioPathInput.value = selected;
  await invoke("select_audio", { path: selected });
  btnConvert.disabled = false;
  statusEl.textContent = "Archivo cargado. Pulsa «Convertir a SRT».";
});

modelSelect.addEventListener("change", async () => {
  await invoke("select_model", { model: modelSelect.value });
});

btnConvert.addEventListener("click", async () => {
  const audioPath = audioPathInput.value;
  const model = modelSelect.value;
  const maxWords = Math.max(0, parseInt(maxWordsInput.value, 10) || 0);
  if (!audioPath) return;

  btnConvert.disabled = true;
  btnAudio.disabled = true;
  modelSelect.disabled = true;
  maxWordsInput.disabled = true;
  progressBar.style.width = "0%";
  statusEl.textContent = "Iniciando…";

  try {
    const srtContent = await invoke<string>("convert_audio", {
      audioPath,
      model,
      maxWordsPerLine: maxWords,
    });

    const baseName = audioPath.split(/[\\/]/).pop()!.replace(/\.mp3$/i, "");
    const savePath = await save({
      title: "Guardar subtítulos como",
      defaultPath: `${baseName}.srt`,
      filters: [{ name: "Subtítulos", extensions: ["srt"] }],
    });

    if (!savePath) {
      statusEl.textContent = "Guardado cancelado. La transcripción no se ha escrito.";
      return;
    }

    await invoke("save_srt", { path: savePath, content: srtContent });
    statusEl.textContent = `Listo. SRT guardado en: ${savePath}`;
  } catch (err) {
    statusEl.textContent = `Error: ${String(err)}`;
  } finally {
    btnConvert.disabled = false;
    btnAudio.disabled = false;
    modelSelect.disabled = false;
    maxWordsInput.disabled = false;
  }
});

init();