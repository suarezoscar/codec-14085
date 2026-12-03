"""Unit tests using purely synthetic data (zero copyrighted assets)."""

from __future__ import annotations

import struct
import numpy as np
import pytest

from mgs_tts_dub.audio.ai_tts import match_psx_eq
from mgs_tts_dub.audio.codec_sync import align_codec_to_cues
from mgs_tts_dub.builder.gecko_codes import ensure_spanish_codes_ini
from mgs_tts_dub.formats.gc_dsp import decode_gc_dsp, encode_gc_dsp, encode_gc_dsp_to_budget
from mgs_tts_dub.formats.psx_adpcm import decode_spu_adpcm
from mgs_tts_dub.formats.tts_codec import decode_tts_text, normalize_for_tts
from mgs_tts_dub.formats.tts_demo import TtsDemoArchive
from mgs_tts_dub.formats.tts_movie import TtsMovieArchive
from mgs_tts_dub.formats.tts_vox import SubtitleCue, TtsVoxArchive
from mgs_tts_dub.paths import get_profiles_root, list_available_profiles


def test_psx_adpcm_silent_block() -> None:
    # 16-byte silent SPU-ADPCM block (shift=12, filter=0, flags=2, zero nibbles)
    block = bytes([0x0C, 0x02] + [0x00] * 14)
    pcm = decode_spu_adpcm(block)
    assert len(pcm) == 28
    assert float(np.max(np.abs(pcm))) == 0.0


def test_tts_vox_synthetic_roundtrip() -> None:
    # Build a minimal synthetic voiced block matching shared/vox.dat layout
    fake_ogg = b"OggS" + b"\x00\x02" + struct.pack("<q", 32000) + b"\x00" * 12 + bytes([1, 4]) + b"TEST"
    padded_len = (len(fake_ogg) + 15) & ~15

    blk = bytearray()
    blk.extend(struct.pack(">IIII", 0x10, 0x10, 0, 1))
    blk.extend(struct.pack(">IIII", 0x01, 0x20, 0, 8))
    blk.extend(bytes.fromhex("00000007000020006666666666666666"))
    blk.extend(struct.pack(">IIII", 0x01, 16 + padded_len, 0, len(fake_ogg)))
    blk.extend(fake_ogg + b"\x00" * (padded_len - len(fake_ogg)))
    blk.extend(struct.pack(">IIII", 0x01, 0x10, 1, 0))
    blk.extend(struct.pack(">IIII", 0xF0, 0x10, 301, 0))
    blk.extend(b"\x00" * (0x800 - len(blk)))

    arch = TtsVoxArchive(bytes(blk))
    assert len(arch.blocks) == 1
    assert len(arch.voiced_blocks) == 1
    assert arch.extract_ogg(arch.voiced_blocks[0]) == fake_ogg

    rebuilt = arch.repack({0: fake_ogg})
    assert len(rebuilt) == 0x800
    arch2 = TtsVoxArchive(rebuilt)
    assert arch2.extract_ogg(arch2.voiced_blocks[0]) == fake_ogg


def test_matcher_normalization_and_scoring() -> None:
    pytest.importorskip("rapidfuzz")
    from mgs_tts_dub.research.matcher import normalize_text, score_pair

    t = normalize_text("Dr. Emmerich, watch out for Fox Hound and Metal Gear!")
    p = normalize_text("Dr. America, watch out for foxhound and mental gear")
    comb, txt, dur = score_pair(t, p, 5.0, 5.2)
    assert comb > 0.90
    assert dur == 1.0


def test_gecko_codes_ini_strips_creator(tmp_path) -> None:
    p = tmp_path / "codes.ini"
    assert ensure_spanish_codes_ini(p) is True
    txt = p.read_text()
    assert "$Language Modifier - Spanish [Ralf]" in txt
    assert "\n$Language Modifier - Spanish\n" in txt
    assert ensure_spanish_codes_ini(p) is False


def test_tts_movie_synthetic_roundtrip() -> None:
    fake_ogg = b"OggS" + b"\x00\x02" + struct.pack("<q", 44100) + b"\x00" * 12 + bytes([1, 4]) + b"TEST"
    padded_len = (len(fake_ogg) + 15) & ~15
    blk = bytearray()
    blk.extend(struct.pack(">IIII", 0x10, 0x10, 0, 0x0E))
    blk.extend(struct.pack(">IIII", 0x10, 0x10, 0, 0x01))
    blk.extend(struct.pack(">IIII", 0x01, 0x20, 0, 8))
    blk.extend(bytes.fromhex("00000007000020006666666666666666"))
    blk.extend(struct.pack(">IIII", 0x01, 16 + padded_len, 0, len(fake_ogg)))
    blk.extend(fake_ogg + b"\x00" * (padded_len - len(fake_ogg)))
    blk.extend(struct.pack(">IIII", 0x0E, 0x20, 10, 0))
    blk.extend(b"\xAA" * 16)
    blk.extend(struct.pack(">IIII", 0x01, 0x10, 1, 0))
    blk.extend(struct.pack(">IIII", 0xF0, 0x10, 301, 0))
    blk.extend(b"\x00" * (0x800 - len(blk)))

    arch = TtsMovieArchive(bytes(blk))
    assert len(arch.voiced_blocks) == 1
    rebuilt = arch.repack({0: fake_ogg})
    assert len(rebuilt) == 0x800
    arch2 = TtsMovieArchive(rebuilt)
    assert arch2.extract_ogg(arch2.voiced_blocks[0]) == fake_ogg


def test_tts_demo_synthetic_roundtrip() -> None:
    fake_ogg = b"OggS" + b"\x00\x02" + struct.pack("<q", 44100) + b"\x00" * 12 + bytes([1, 4]) + b"DEMO"
    padded_len = (len(fake_ogg) + 15) & ~15
    blk = bytearray()
    blk.extend(struct.pack(">IIII", 0x10, 0x10, 0, 0x02))
    blk.extend(struct.pack(">IIII", 0x10, 0x10, 0, 0x01))
    blk.extend(struct.pack(">IIII", 0x01, 0x20, 0, 8))
    blk.extend(bytes.fromhex("00000007000020006666666666666666"))
    blk.extend(struct.pack(">IIII", 0x01, 16 + padded_len, 0, len(fake_ogg)))
    blk.extend(fake_ogg + b"\x00" * (padded_len - len(fake_ogg)))
    blk.extend(struct.pack(">IIII", 0x02, 0x20, 5, 0))
    blk.extend(b"\x55" * 16)
    blk.extend(struct.pack(">IIII", 0x01, 0x10, 1, 0))
    blk.extend(struct.pack(">IIII", 0xF0, 0x10, 301, 0))
    blk.extend(b"\x00" * (0x800 - len(blk)))

    arch = TtsDemoArchive(bytes(blk))
    assert len(arch.voiced_blocks) == 1
    rebuilt = arch.repack({0: fake_ogg})
    assert len(rebuilt) == 0x800
    assert TtsDemoArchive(rebuilt).extract_ogg(TtsDemoArchive(rebuilt).voiced_blocks[0]) == fake_ogg


def test_codec_sync_places_two_turns_on_cues() -> None:
    sr = 16000
    # Two 1.0s tones separated by 0.5s silence (2.5s total) mapped to cues at [0..1.5s] and [2.0..3.5s]
    t = np.linspace(0, 1.0, sr, dtype=np.float32)
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    pcm = np.concatenate([tone, np.zeros(sr // 2, dtype=np.float32), tone])
    cues = [SubtitleCue(0, 450, 1), SubtitleCue(600, 1050, 2)]
    aligned = align_codec_to_cues(pcm, sr, cues, target_total_len=int(3.6 * sr))
    assert len(aligned) == int(3.6 * sr)
    # Second tone should start around 2.0s (sample 32000), silent around 1.5s (sample 24000)
    assert float(np.max(np.abs(aligned[int(1.4 * sr) : int(1.8 * sr)]))) < 0.01
    assert float(np.max(np.abs(aligned[int(2.1 * sr) : int(2.8 * sr)]))) > 0.3


def test_gc_dsp_adpcm_roundtrip_and_budget() -> None:
    sr = 32000
    t = np.linspace(0, 0.25, sr // 4, dtype=np.float32)
    sig = 0.6 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1100 * t)
    dsp = encode_gc_dsp(sig, sample_rate=sr)
    dec, sr2 = decode_gc_dsp(dsp)
    assert sr2 == sr and len(dec) == len(sig)
    err = float(np.mean((sig - dec) ** 2))
    assert err < 1e-3  # >30 dB SNR
    # Fit into a tighter budget by stepping down sample rate
    tight = encode_gc_dsp_to_budget(sig, sr, max_bytes=3000, preferred_sr=sr)
    assert len(tight) == 3000


def test_tts_codec_decode_and_normalize() -> None:
    raw = b"\x1f\x41Acci\x1f\x18n con Stick C y O2? (Emocionado)\n"
    dec = decode_tts_text(raw)
    assert dec == "¿Acción con Stick C y O2? (Emocionado)"
    norm = normalize_for_tts(dec, "es")
    assert "Stick Ce" in norm
    assert "O dos" in norm
    assert "Emocionado" not in norm


def test_match_psx_eq_preserves_shape_and_bounds() -> None:
    t24 = np.linspace(0, 0.5, 12000, dtype=np.float32)
    t22 = np.linspace(0, 0.5, 11025, dtype=np.float32)
    synth = 0.4 * np.sin(2 * np.pi * 600 * t24) + 0.2 * np.sin(2 * np.pi * 4000 * t24)
    ref = 0.3 * np.sin(2 * np.pi * 600 * t22)
    out = match_psx_eq(synth, 24000, ref, 22050, mix=0.7)
    assert out.dtype == np.float32
    assert abs(len(out) - 11025) <= 2
    assert float(np.max(np.abs(out))) <= 0.98
    assert np.all(np.isfinite(out))


def test_profiles_discovery() -> None:
    root = get_profiles_root()
    assert root.is_dir()
    assert "psx-es-pal" in list_available_profiles()
