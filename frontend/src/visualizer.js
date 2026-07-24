import { getAnalyserNode } from './audio-engine.js';

let canvas, ctx;
let animFrameId = null;
let dataArray;

const PARTICLE_COUNT = 80;
let particles = [];

class Particle {
  constructor() {
    this.reset();
  }

  reset() {
    const width = canvas?.width || 800;
    const height = canvas?.height || 120;
    this.x = Math.random() * width;
    this.y = Math.random() * height;
    this.vx = (Math.random() - 0.5) * 0.5;
    this.vy = (Math.random() - 0.5) * 0.5;
    this.size = Math.random() * 2 + 0.5;
    this.alpha = Math.random() * 0.5 + 0.3;
  }

  update(width, height, energy) {
    this.x += this.vx * (1 + energy);
    this.y += this.vy * (1 + energy);
    if (this.x < 0) this.x = width;
    if (this.x > width) this.x = 0;
    if (this.y < 0) this.y = height;
    if (this.y > height) this.y = 0;
  }
}

export function initVisualizer(canvasEl) {
  canvas = canvasEl;
  ctx = canvas.getContext('2d');

  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);

  for (let i = 0; i < PARTICLE_COUNT; i++) {
    particles.push(new Particle());
  }

  animate();
}

function resizeCanvas() {
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * window.devicePixelRatio;
  canvas.height = rect.height * window.devicePixelRatio;
  ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
}

function getEnergyLevel() {
  const analyser = getAnalyserNode();
  if (!analyser || !dataArray) return 0;

  analyser.getByteTimeDomainData(dataArray);
  let sum = 0;
  for (let i = 0; i < dataArray.length; i++) {
    const normalized = dataArray[i] / 128.0 - 1.0;
    sum += normalized * normalized;
  }
  return Math.sqrt(sum / dataArray.length);
}

function animate() {
  if (!canvas || !ctx) {
    animFrameId = requestAnimationFrame(animate);
    return;
  }

  const width = canvas.width / window.devicePixelRatio;
  const height = canvas.height / window.devicePixelRatio;

  const analyser = getAnalyserNode();
  if (analyser && !dataArray) {
    dataArray = new Uint8Array(analyser.fftSize);
  }

  const energy = getEnergyLevel();

  ctx.fillStyle = 'rgba(10, 10, 15, 0.3)';
  ctx.fillRect(0, 0, width, height);

  if (analyser && dataArray) {
    const freqData = new Uint8Array(analyser.fftSize);
    analyser.getByteFrequencyData(freqData);

    const barWidth = width / 64;
    for (let i = 0; i < 64; i++) {
      const value = freqData[i] / 255;
      const barHeight = value * height * 0.8;
      const hue = (i * 4 + energy * 360) % 360;

      const gradient = ctx.createLinearGradient(0, height, 0, height - barHeight);
      gradient.addColorStop(0, `hsla(${hue}, 80%, 50%, ${0.1 + value * 0.6})`);
      gradient.addColorStop(1, `hsla(${hue + 30}, 90%, 60%, ${0.3 + value * 0.7})`);

      ctx.fillStyle = gradient;
      ctx.fillRect(i * barWidth, height - barHeight, barWidth - 1, barHeight);
    }
  }

  particles.forEach(p => {
    p.update(width, height, energy);
    const hue = (p.x / width * 360 + Date.now() * 0.05) % 360;
    ctx.fillStyle = `hsla(${hue}, 80%, 60%, ${p.alpha})`;
    ctx.beginPath();
    const pulseSize = p.size * (1 + energy * 3);
    ctx.arc(p.x, p.y, pulseSize, 0, Math.PI * 2);
    ctx.fill();
  });

  if (energy > 0.01) {
    ctx.strokeStyle = `hsla(${energy * 360}, 100%, 50%, ${energy * 0.5})`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    for (let i = 0; i < width; i += 2) {
      const waveY = height / 2 + Math.sin(i * 0.05 + Date.now() * 0.003) * height * 0.3 * energy;
      ctx.lineTo(i, waveY);
    }
    ctx.stroke();
  }

  animFrameId = requestAnimationFrame(animate);
}

export function destroyVisualizer() {
  if (animFrameId) {
    cancelAnimationFrame(animFrameId);
    animFrameId = null;
  }
  particles = [];
  dataArray = null;
  canvas = null;
  ctx = null;
}
