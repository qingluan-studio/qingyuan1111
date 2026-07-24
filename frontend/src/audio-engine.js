const AudioContext = window.AudioContext || window.webkitAudioContext;

let audioCtx = null;
let masterGain = null;
let activeVoices = [];
let isPlaying = false;
let analyserNode = null;

export function initAudio() {
  if (audioCtx) return true;
  try {
    audioCtx = new AudioContext({ sampleRate: 44100 });
    masterGain = audioCtx.createGain();
    masterGain.gain.value = 0.3;
    masterGain.connect(audioCtx.destination);

    analyserNode = audioCtx.createAnalyser();
    analyserNode.fftSize = 512;
    analyserNode.smoothingTimeConstant = 0.7;
    analyserNode.connect(masterGain);

    return true;
  } catch (e) {
    console.error('Audio init failed:', e);
    return false;
  }
}

function createOscillator(voice, time) {
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  const filter = audioCtx.createBiquadFilter();
  const panner = audioCtx.createStereoPanner();
  const lfo = audioCtx.createOscillator();
  const lfoGain = audioCtx.createGain();

  const waveformMap = ['sine', 'triangle', 'sawtooth', 'square', 'sawtooth', 'sawtooth'];
  osc.type = waveformMap[voice.waveform] || 'sine';
  osc.frequency.value = voice.frequency;

  const filterMap = {
    'lowpass': 'lowpass', 'highpass': 'highpass',
    'bandpass': 'bandpass', 'notch': 'notch',
    'peaking': 'peaking', 'lowshelf': 'lowshelf', 'highshelf': 'highshelf'
  };
  filter.type = filterMap[voice.filter?.type] || 'lowpass';
  filter.frequency.value = voice.filter?.cutoff || 2000;
  filter.Q.value = voice.filter?.resonance || 1;

  gain.gain.setValueAtTime(0, time);

  const attack = voice.envelope?.attack || 0.01;
  const decay = voice.envelope?.decay || 0.1;
  const sustain = voice.envelope?.sustain || 0.5;
  const release = voice.envelope?.release || 0.5;

  const noteDuration = 60 / (voice._bpm || 120) * 2;

  gain.gain.linearRampToValueAtTime(voice.amplitude || 0.3, time + attack);
  gain.gain.linearRampToValueAtTime(sustain, time + attack + decay);
  gain.gain.linearRampToValueAtTime(sustain, time + noteDuration - release);
  gain.gain.linearRampToValueAtTime(0, time + noteDuration);

  panner.pan.value = voice.pan || 0;

  lfo.frequency.value = voice.lfo?.rate || 4;
  lfoGain.gain.value = voice.lfo?.depth || 5;

  if (voice.lfo?.target === 'pitch') {
    lfo.connect(lfoGain);
    lfoGain.connect(osc.frequency);
  } else if (voice.lfo?.target === 'amplitude') {
    lfo.connect(lfoGain);
    lfoGain.connect(gain.gain);
  } else if (voice.lfo?.target === 'filter') {
    lfo.connect(lfoGain);
    lfoGain.connect(filter.frequency);
  } else if (voice.lfo?.target === 'pan') {
    lfo.connect(lfoGain);
    lfoGain.connect(panner.pan);
  }

  osc.connect(filter);
  filter.connect(gain);
  gain.connect(panner);
  panner.connect(analyserNode);

  osc.start(time);
  osc.stop(time + noteDuration + 0.1);
  lfo.start(time);
  lfo.stop(time + noteDuration + 0.1);

  const voiceObj = { osc, gain, filter, panner, lfo, lfoGain, stopTime: time + noteDuration + 0.1 };
  activeVoices.push(voiceObj);

  return voiceObj;
}

let scheduleTimer = null;
let totalPointsAccumulated = 0;

export function playMusic(voiceEnergies, bpm = 120) {
  if (!audioCtx) {
    if (!initAudio()) return { success: false, error: 'Cannot init audio' };
  }

  if (audioCtx.state === 'suspended') {
    audioCtx.resume();
  }

  stopMusic();

  isPlaying = true;
  const now = audioCtx.currentTime;
  const noteInterval = 60 / bpm;
  totalPointsAccumulated += voiceEnergies.length;

  voiceEnergies.forEach((voice, i) => {
    const startTime = now + i * noteInterval;
    voice._bpm = bpm;
    createOscillator(voice, startTime);
  });

  scheduleTimer = setTimeout(() => {
    cleanupVoices();
  }, (voiceEnergies.length * noteInterval + 5) * 1000);

  return { success: true, voices: voiceEnergies.length, total: totalPointsAccumulated };
}

function cleanupVoices() {
  const now = audioCtx?.currentTime || 0;
  activeVoices = activeVoices.filter(v => v.stopTime > now);
}

export function stopMusic() {
  isPlaying = false;
  if (scheduleTimer) {
    clearTimeout(scheduleTimer);
    scheduleTimer = null;
  }

  if (audioCtx) {
    const now = audioCtx.currentTime;
    activeVoices.forEach(v => {
      try {
        v.gain.gain.cancelScheduledValues(now);
        v.gain.gain.linearRampToValueAtTime(0, now + 0.05);
      } catch (e) {}
    });
  }

  setTimeout(() => {
    activeVoices.forEach(v => {
      try { v.osc.stop(); } catch (e) {}
      try { v.lfo.stop(); } catch (e) {}
    });
    activeVoices = [];
  }, 100);
}

export function getAnalyserNode() {
  return analyserNode;
}

export function getAudioStatus() {
  return {
    initialized: !!audioCtx,
    playing: isPlaying,
    state: audioCtx?.state || 'uninitialized',
    activeVoices: activeVoices.length,
    totalPoints: totalPointsAccumulated,
  };
}

export function setMasterVolume(vol) {
  if (masterGain) {
    masterGain.gain.value = vol;
  }
}
