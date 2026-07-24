import numpy as np
from fastapi import APIRouter, Query, HTTPException
from typing import Optional
from pydantic import BaseModel, Field
from ..engine.sample_points import ChaosSampleEngine, ChaosSystem, FractalSource
from ..engine.virtual_electricity import VirtualPowerGrid
from ..engine.music_model import VirtualMusicModel, MusicModelConfig
from ..engine.model_persistence import TrainedModel
from ..engine.training import ModelTrainer

router = APIRouter(prefix="/api/v1", tags=["virtual-music"])

sample_engine = ChaosSampleEngine()
power_grid = VirtualPowerGrid()
music_model = VirtualMusicModel()
trainer = ModelTrainer(sample_engine, power_grid)

_training_state = {
    "running": False,
    "completed": 0,
    "total": 0,
    "progress": 0.0,
    "batch_progress": 0.0,
    "model": None,
    "error": None,
}


class GenerateRequest(BaseModel):
    count: int = Field(default=100000, ge=100, le=10_000_000, description="采样点数量")
    system: str = Field(default="lorenz", description="混沌系统: lorenz/rossler/aizawa/chen/halvorsen/sprott")
    scale: str = Field(default="pentatonic", description="音阶")
    intensity: float = Field(default=1.0, ge=0.1, le=2.0, description="强度")
    bpm: float = Field(default=120.0, ge=20.0, le=300.0, description="BPM")
    voice_count: int = Field(default=4, ge=1, le=32, description="声部数")
    seed: int = Field(default=42, description="随机种子")
    preset: Optional[str] = Field(default=None, description="预设名称")


class ConfigUpdateRequest(BaseModel):
    scale: Optional[str] = None
    base_freq: Optional[float] = None
    bpm: Optional[float] = None
    intensity: Optional[float] = None
    voice_count: Optional[int] = None
    system: Optional[str] = None
    seed: Optional[int] = None
    master_volume: Optional[float] = None


class TrainRequest(BaseModel):
    points_per_combination: int = Field(default=10_000_000, ge=100_000, le=50_000_000, description="每个组合的采样点数")
    batch_size: int = Field(default=500_000, ge=10_000, le=2_000_000, description="批次大小")
    seed: int = Field(default=42, description="随机种子")
    systems: Optional[list] = Field(default=None, description="指定训练的系统")
    scales: Optional[list] = Field(default=None, description="指定训练的音阶")


def _training_callback(completed: int, total: int, overall: float, batch_progress: float):
    _training_state["completed"] = completed
    _training_state["total"] = total
    _training_state["progress"] = round(overall, 4)
    _training_state["batch_progress"] = round(batch_progress, 4)


@router.get("/status")
async def get_status():
    return music_model.get_state()


@router.get("/presets")
async def list_presets():
    return {"presets": music_model.get_presets()}


@router.post("/preset/{preset_name}")
async def apply_preset(preset_name: str):
    try:
        config = music_model.apply_preset(preset_name)
        return {"status": "ok", "config": music_model.get_state()}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/configure")
async def update_config(req: ConfigUpdateRequest):
    kwargs = {k: v for k, v in req.model_dump().items() if v is not None}
    music_model.update_config(**kwargs)
    return {"status": "ok", "config": music_model.get_state()}


@router.post("/generate")
async def generate_points(req: GenerateRequest):
    if req.preset and req.preset in VirtualMusicModel.PRESETS:
        music_model.apply_preset(req.preset)
    elif any([
        req.scale != "pentatonic", req.intensity != 1.0,
        req.bpm != 120.0, req.voice_count != 4,
        req.system != "lorenz", req.seed != 42
    ]):
        music_model.update_config(
            scale=req.scale, intensity=req.intensity,
            bpm=req.bpm, voice_count=req.voice_count,
            system=req.system, seed=req.seed
        )

    config = music_model.config

    try:
        chaos_sys = ChaosSystem(req.system)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown chaos system: {req.system}")

    points = list(sample_engine.generate_chaos_stream(
        system=chaos_sys,
        count=req.count,
        seed=config.seed
    ))

    voice_energies = power_grid.convert_to_voice_energy(
        points=points,
        voice_id=0,
        scale=config.scale,
        intensity=config.intensity,
        bpm=config.bpm,
        voice_count=config.voice_count
    )

    frame_data = music_model.generate_frame_data(voice_energies)

    return {
        **frame_data,
        "meta": {
            "points_generated": req.count,
            "voices_produced": len(voice_energies),
            "system_used": req.system,
        }
    }


@router.post("/generate/hybrid")
async def generate_hybrid(
    count: int = Query(default=1000000, ge=1000, le=50_000_000),
    scale: str = Query(default="pentatonic"),
    intensity: float = Query(default=1.0, ge=0.1, le=2.0),
    bpm: float = Query(default=120.0, ge=20.0, le=300.0),
    voice_count: int = Query(default=8, ge=1, le=32),
    seed: int = Query(default=42),
):
    points = list(sample_engine.generate_hybrid_stream(count=count, seed=seed))

    voice_energies = power_grid.convert_to_voice_energy(
        points=points, voice_id=0, scale=scale,
        intensity=intensity, bpm=bpm, voice_count=voice_count
    )

    frame_data = music_model.generate_frame_data(voice_energies)

    return {
        **frame_data,
        "meta": {
            "points_generated": count,
            "voices_produced": len(voice_energies),
            "systems_used": [s.value for s in ChaosSystem],
            "fractal_sources": [s.value for s in FractalSource],
        }
    }


@router.post("/generate/stream")
async def generate_stream(
    count: int = Query(default=10000000, ge=100000, le=100_000_000),
    scale: str = Query(default="pentatonic"),
    intensity: float = Query(default=1.0, ge=0.1, le=2.0),
    bpm: float = Query(default=120.0, ge=20.0, le=300.0),
    voice_count: int = Query(default=4, ge=1, le=32),
    seed: int = Query(default=42),
):
    total = 0
    frames = []
    batch_size = 500000

    for batch in sample_engine.generate_high_density_batch(
        target_count=count,
        batch_size=batch_size,
        seed=seed
    ):
        voice_energies = power_grid.convert_to_voice_energy(
            points=batch, voice_id=0, scale=scale,
            intensity=intensity, bpm=bpm, voice_count=voice_count
        )
        frames.append(music_model.generate_frame_data(voice_energies))
        total += len(batch)

    return {
        "frames": frames,
        "meta": {
            "total_points": total,
            "batch_count": len(frames),
            "batch_size": batch_size,
        }
    }


@router.get("/scale/{scale_name}")
async def get_scale_notes(scale_name: str):
    scale_degrees = power_grid.MUSICAL_SCALES.get(scale_name)
    if scale_degrees is None:
        available = list(power_grid.MUSICAL_SCALES.keys())
        raise HTTPException(status_code=404, detail=f"Unknown scale: {scale_name}. Available: {available}")

    base_freq = music_model.config.base_freq
    notes = []
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

    for degree in scale_degrees:
        freq = base_freq * (2 ** (degree / 12.0))
        note_idx = int((12 * np.log2(freq / 16.35)) + 0.5) % 12
        notes.append({
            "degree": degree,
            "note": note_names[note_idx],
            "frequency": round(freq, 2)
        })

    return {"scale": scale_name, "base_freq": base_freq, "notes": notes}


@router.get("/systems")
async def list_systems():
    return {
        "chaos_systems": [s.value for s in ChaosSystem],
        "fractal_sources": [s.value for s in FractalSource],
        "scales": list(power_grid.MUSICAL_SCALES.keys()),
    }


@router.post("/train")
async def start_training(req: TrainRequest):
    if _training_state["running"]:
        return {
            "status": "already_running",
            "progress": _training_state["progress"],
            "completed": _training_state["completed"],
            "total": _training_state["total"],
        }

    _training_state["running"] = True
    _training_state["completed"] = 0
    _training_state["progress"] = 0.0
    _training_state["error"] = None
    _training_state["model"] = None

    global_trainer = ModelTrainer(sample_engine, power_grid)
    global_trainer.set_progress_callback(_training_callback)

    try:
        model = global_trainer.train_full(
            points_per_combination=req.points_per_combination,
            batch_size=req.batch_size,
            seed=req.seed,
            systems=req.systems,
            scales=req.scales,
        )
        _training_state["model"] = model
        _training_state["running"] = False
        return {
            "status": "completed",
            "summary": model.summary(),
            "training_summary": model.training_summary,
        }
    except Exception as e:
        _training_state["error"] = str(e)
        _training_state["running"] = False
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/train/status")
async def training_status():
    model_info = None
    if _training_state["model"]:
        model_info = {
            "total_points": _training_state["model"].total_points,
            "systems": list(_training_state["model"].system_profiles.keys()),
            "scales": list(_training_state["model"].scale_profiles.keys()),
            "dominant_systems": _training_state["model"].global_profile.dominant_systems,
            "duration": _training_state["model"].global_profile.training_duration_seconds,
        }

    return {
        "running": _training_state["running"],
        "progress": _training_state["progress"],
        "completed": _training_state["completed"],
        "total": _training_state["total"],
        "batch_progress": _training_state["batch_progress"],
        "model": model_info,
        "error": _training_state["error"],
    }


@router.post("/model/save")
async def save_model(path: str = Query(default="/workspace/trained_model.json", description="保存路径")):
    if _training_state["model"] is None:
        raise HTTPException(status_code=404, detail="没有已训练的模型。请先调用 /train")
    _training_state["model"].save(path)
    return {"status": "saved", "path": path, "total_points": _training_state["model"].total_points}


@router.post("/model/load")
async def load_model(path: str = Query(default="/workspace/trained_model.json", description="加载路径")):
    try:
        model = TrainedModel.load(path)
        _training_state["model"] = model
        return {"status": "loaded", "summary": model.summary()}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"模型文件不存在: {path}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/info")
async def model_info():
    if _training_state["model"] is None:
        raise HTTPException(status_code=404, detail="没有已训练的模型。请先训练或加载模型")

    model = _training_state["model"]
    system_summaries = {}
    for name, profile in model.system_profiles.items():
        system_summaries[name] = {
            "point_count": profile.point_count,
            "freq_peak": round(float(profile.freq_histogram.edges[
                int(np.argmax(profile.freq_histogram.counts))
            ]), 1) if profile.freq_histogram.counts.sum() > 0 else 0,
            "entropy_avg": round(profile.entropy_avg, 4),
            "velocity_avg": round(profile.velocity_avg, 4),
            "amplitude_mean": round(profile.amplitude_stats["mean"], 4),
        }

    scale_summaries = {}
    for name, profile in model.scale_profiles.items():
        if profile.point_count > 0:
            dominant_note = int(np.argmax(profile.note_usage))
            note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
            scale_summaries[name] = {
                "point_count": profile.point_count,
                "dominant_note": note_names[dominant_note],
                "amplitude_mean": round(profile.amplitude_stats["mean"], 4),
            }

    energy_summary = {
        "pitch_voltage_peak": int(np.argmax(model.energy_distribution.pitch_voltage)) / 10.0,
        "amplitude_current_peak": int(np.argmax(model.energy_distribution.amplitude_current)) / 20.0,
        "rhythm_impulse_peak": int(np.argmax(model.energy_distribution.rhythm_impulse)) / 10.0,
        "entropy_flux_peak": int(np.argmax(model.energy_distribution.entropy_flux)) / 20.0,
        "sample_count": model.energy_distribution.sample_count,
    }

    return {
        "version": model.version,
        "total_points": model.total_points,
        "creation_timestamp": model.creation_timestamp,
        "systems": system_summaries,
        "scales": scale_summaries,
        "global": {
            "dominant_systems": model.global_profile.dominant_systems,
            "training_duration_seconds": model.global_profile.training_duration_seconds,
        },
        "energy_distribution": energy_summary,
        "preset_weights": model.preset_weights,
    }
