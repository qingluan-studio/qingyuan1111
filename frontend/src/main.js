import { initAudio, playMusic, stopMusic, getAudioStatus, setMasterVolume } from './audio-engine.js';
import { initVisualizer } from './visualizer.js';

const API_BASE = '/api/v1';

let totalPoints = 0;
let currentPreset = null;

function $(id) { return document.getElementById(id); }

function log(msg) {
  const area = $('logArea');
  const now = new Date().toLocaleTimeString();
  area.innerHTML += `<div class="log-entry"><span class="ts">[${now}]</span> ${msg}</div>`;
  area.scrollTop = area.scrollHeight;
}

function formatNumber(n) {
  if (n >= 1e8) return (n / 1e8).toFixed(1) + '亿';
  if (n >= 1e4) return (n / 1e4).toFixed(1) + '万';
  return n.toLocaleString();
}

async function apiCall(method, path, body) {
  const opts = {
    method,
    headers: { 'Content-Type': 'application/json' },
  };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch(`${API_BASE}${path}`, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function checkStatus() {
  try {
    const data = await apiCall('GET', '/status');
    $('statusBackend').classList.remove('off');
    totalPoints = data.grid_stats?.total_points || 0;
    $('statusCount').textContent = formatNumber(totalPoints) + ' 采样点';
    $('statusWatts').textContent = (data.grid_stats?.virtual_wattage || 0).toFixed(1) + ' W';
    if (data.config?.preset) {
      currentPreset = data.config.preset;
      updatePresetButtons();
    }
  } catch (e) {
    $('statusBackend').classList.add('off');
  }
}

async function loadPresets() {
  try {
    const data = await apiCall('GET', '/presets');
    renderPresets(data.presets);
  } catch (e) {
    log('获取预设失败: ' + e.message);
  }
}

function renderPresets(presets) {
  const grid = $('presetGrid');
  grid.innerHTML = '';
  const names = {
    cosmic_drone: '宇宙低吟',
    quantum_pulse: '量子脉冲',
    fractal_garden: '分形花园',
    electric_storm: '电暴',
    dream_field: '梦境场',
    void_resonance: '虚空共鸣',
    neon_jungle: '霓虹丛林',
    time_dilation: '时间膨胀',
  };

  Object.entries(presets).forEach(([key, cfg]) => {
    const btn = document.createElement('button');
    btn.className = 'preset-btn';
    if (key === currentPreset) btn.classList.add('active');
    btn.textContent = names[key] || key;
    btn.onclick = () => applyPreset(key);
    grid.appendChild(btn);
  });
}

function updatePresetButtons() {
  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.classList.remove('active');
    if (btn.textContent === currentPreset) btn.classList.add('active');
  });
}

async function applyPreset(name) {
  try {
    const data = await apiCall('POST', `/preset/${name}`);
    currentPreset = name;
    updatePresetButtons();
    updateControls(data.config);
    log(`应用预设: ${name}`);
  } catch (e) {
    log('预设应用失败: ' + e.message);
  }
}

function updateControls(config) {
  if (config.system) $('systemSelect').value = config.system;
  if (config.scale) $('scaleSelect').value = config.scale;
  if (config.intensity != null) {
    $('intensity').value = config.intensity * 100;
    $('intensityVal').textContent = config.intensity.toFixed(1);
  }
  if (config.bpm) {
    $('bpm').value = config.bpm;
    $('bpmVal').textContent = config.bpm;
  }
  if (config.voice_count) {
    $('voiceCount').value = config.voice_count;
    $('voiceCountVal').textContent = config.voice_count;
  }
}

function getConfig() {
  return {
    system: $('systemSelect').value,
    scale: $('scaleSelect').value,
    intensity: parseInt($('intensity').value) / 100,
    bpm: parseInt($('bpm').value),
    voice_count: parseInt($('voiceCount').value),
    count: parseInt($('pointCountRange').value) * 1000,
    seed: Math.floor(Math.random() * 100000),
  };
}

async function generateMusic() {
  const config = getConfig();
  log(`生成 ${formatNumber(config.count)} 点 [${config.system}] ${config.bpm}BPM...`);

  $('btnGenerate').disabled = true;
  $('btnHybrid').disabled = true;
  $('btnStream').disabled = true;

  try {
    const data = await apiCall('POST', '/generate', config);

    if (data.frame?.voices?.length > 0) {
      const result = playMusic(data.frame.voices, config.bpm);
      if (result.success) {
        totalPoints += config.count;
        $('pointCount').textContent = formatNumber(totalPoints);
        $('statusCount').textContent = formatNumber(totalPoints) + ' 采样点';
        log(`生成完成: ${data.meta?.voices_produced || 0} 声部, ${formatNumber(result.total || totalPoints)} 总采样点`);
      }
    }
    $('statusAudio').classList.remove('off');
  } catch (e) {
    log('生成失败: ' + e.message);
  } finally {
    $('btnGenerate').disabled = false;
    $('btnHybrid').disabled = false;
    $('btnStream').disabled = false;
  }
}

async function generateHybrid() {
  const config = getConfig();
  const count = config.count;
  log(`混合生成 ${formatNumber(count)} 点...`);

  $('btnGenerate').disabled = true;
  $('btnHybrid').disabled = true;
  $('btnStream').disabled = true;

  try {
    const data = await apiCall('POST', `/generate/hybrid?count=${count}&scale=${config.scale}&intensity=${config.intensity}&bpm=${config.bpm}&voice_count=${config.voice_count}&seed=${config.seed}`);

    if (data.frame?.voices?.length > 0) {
      playMusic(data.frame.voices, config.bpm);
      totalPoints += count;
      $('pointCount').textContent = formatNumber(totalPoints);
      $('statusCount').textContent = formatNumber(totalPoints) + ' 采样点';
      log(`混合生成完成: ${data.meta?.voices_produced || 0} 声部`);
    }
    $('statusAudio').classList.remove('off');
  } catch (e) {
    log('混合生成失败: ' + e.message);
  } finally {
    $('btnGenerate').disabled = false;
    $('btnHybrid').disabled = false;
    $('btnStream').disabled = false;
  }
}

async function streamGenerate() {
  const config = getConfig();
  const count = Math.max(config.count, 10_000_000);
  log(`流式生成 ${formatNumber(count)} 点 (亿级)... 可能需要一些时间`);

  $('btnGenerate').disabled = true;
  $('btnHybrid').disabled = true;
  $('btnStream').disabled = true;

  try {
    const data = await apiCall('POST', `/generate/stream?count=${count}&scale=${config.scale}&intensity=${config.intensity}&bpm=${config.bpm}&voice_count=${config.voice_count}&seed=${config.seed}`);

    if (data.frames?.length > 0) {
      for (const frame of data.frames) {
        if (frame.frame?.voices?.length > 0) {
          playMusic(frame.frame.voices, config.bpm);

          await new Promise(r => setTimeout(r, 2000));
        }
      }
      totalPoints += count;
      $('pointCount').textContent = formatNumber(totalPoints);
      $('statusCount').textContent = formatNumber(totalPoints) + ' 采样点';
      log(`流式生成完成: ${formatNumber(data.meta?.total_points || count)} 总采样点, ${data.meta?.batch_count || 0} 批次`);
    }
    $('statusAudio').classList.remove('off');
  } catch (e) {
    log('流式生成失败: ' + e.message);
  } finally {
    $('btnGenerate').disabled = false;
    $('btnHybrid').disabled = false;
    $('btnStream').disabled = false;
  }
}

async function stopGeneration() {
  stopMusic();
  $('statusAudio').classList.add('off');
  log('已停止');
}

function bindControls() {
  $('intensity').oninput = () => {
    $('intensityVal').textContent = (parseInt($('intensity').value) / 100).toFixed(1);
  };
  $('bpm').oninput = () => {
    $('bpmVal').textContent = $('bpm').value;
  };
  $('voiceCount').oninput = () => {
    $('voiceCountVal').textContent = $('voiceCount').value;
  };
  $('pointCountRange').oninput = () => {
    $('pointCountRangeVal').textContent = $('pointCountRange').value + 'K';
  };
}

function bindButtons() {
  $('btnGenerate').addEventListener('click', async () => {
    await initAudioIfNeeded();
    generateMusic();
  });
  $('btnHybrid').addEventListener('click', async () => {
    await initAudioIfNeeded();
    generateHybrid();
  });
  $('btnStream').addEventListener('click', async () => {
    await initAudioIfNeeded();
    streamGenerate();
  });
  $('btnStop').addEventListener('click', stopGeneration);
}

async function initAudioIfNeeded() {
  if (!initAudio()) {
    log('音频引擎初始化失败');
    return;
  }
  if (window._audioInited) return;
  window._audioInited = true;
  log('音频引擎就绪');
}

function init() {
  bindControls();
  bindButtons();

  const canvas = $('visualizer');
  initVisualizer(canvas);

  checkStatus();
  loadPresets();

  setInterval(checkStatus, 5000);
  setInterval(() => {
    const status = getAudioStatus();
    if (status.playing) {
      $('statusAudio').classList.remove('off');
    } else {
      $('statusAudio').classList.add('off');
    }
  }, 1000);
}

document.addEventListener('DOMContentLoaded', init);
