// SPDX-License-Identifier: MIT OR Apache-2.0

//! Audio rendering throughput benchmark for `libzsnd`.

use std::hint::black_box;
use std::time::Instant;

use libspu2::StereoI16;
use libzsnd::{RenderConfig, ReverbPreset, ZsndBank, ZsndPlayer, HEADER_SIZE};

fn build_bench_bank() -> ZsndBank {
    let mut blk = [0u8; 16];
    blk[1] = 0x03; // loop end + repeat
    for (i, b) in blk[2..].iter_mut().enumerate() {
        *b = if i % 2 == 0 { 0x74 } else { 0x9B };
    }
    let wave = blk.repeat(8);

    // 1 instrument, 1 sample, 1 waveform, 8 looping polyphonic tracks.
    let mut inst = [0u8; 20];
    inst[0..2].copy_from_slice(&0u16.to_le_bytes()); // sample 0
    inst[2..4].copy_from_slice(&0x1000u16.to_le_bytes()); // pitch_scale 1.0
    inst[4] = 127; // volume
    inst[5] = 0; // pan
    inst[6] = 0; // ar
    inst[7] = 0; // dr
    inst[8] = 127; // sr
    inst[9] = 8; // rr
    inst[10] = 15; // sl
    inst[17] = 0; // reverb enabled

    let mut sample = [0u8; 12];
    sample[0..2].copy_from_slice(&0u16.to_le_bytes()); // waveform 0
    sample[2..4].copy_from_slice(&0x1000u16.to_le_bytes()); // base_pitch 44.1 kHz

    let notes = [48u8, 52, 55, 60, 64, 67, 72, 76];
    let mut track_chunks = Vec::with_capacity(notes.len());
    for &base_note in &notes {
        let mut chunk = Vec::new();
        chunk.extend_from_slice(b"ZTRK");
        for step in 0..4u8 {
            let note = base_note + step * 2;
            // timing 4: dt8=125ms (0 for first), dur8=110ms
            let dt = if step == 0 { 0 } else { 125 };
            chunk.extend_from_slice(&[0x04, dt, 110, note, 100]);
        }
        // Jump back to offset 0 after 125ms
        chunk.extend_from_slice(&[0x30 | 3, 125]);
        chunk.extend_from_slice(&0u32.to_le_bytes());
        track_chunks.push(chunk);
    }

    let off0 = HEADER_SIZE;
    let off1 = off0 + 20;
    let off2 = off1 + 12;
    let off3 = off2 + 8;
    let off4 = off3;
    let off5 = off4 + track_chunks.len() * 16;
    let off6 = off5;

    let mut cursor = off6;
    let mut track_offsets = Vec::with_capacity(track_chunks.len());
    let mut track_blob = Vec::new();
    for chunk in &track_chunks {
        track_offsets.push(cursor as u32);
        track_blob.extend_from_slice(chunk);
        cursor += chunk.len();
    }
    let dir_size = cursor;
    let wave_off = (dir_size + 15) & !15;
    let total = wave_off + wave.len();

    let mut out = vec![0u8; total];
    out[0..8].copy_from_slice(b"ZSNDPSX ");
    out[8..12].copy_from_slice(&(total as u32).to_le_bytes());
    out[12..16].copy_from_slice(&(dir_size as u32).to_le_bytes());
    let secs = [
        (1u32, off0 as u32),
        (1, off1 as u32),
        (1, off2 as u32),
        (0, off3 as u32),
        (track_chunks.len() as u32, off4 as u32),
        (0, off5 as u32),
        (0, off6 as u32),
    ];
    for (i, (c, o)) in secs.iter().enumerate() {
        out[16 + i * 8..20 + i * 8].copy_from_slice(&c.to_le_bytes());
        out[20 + i * 8..24 + i * 8].copy_from_slice(&o.to_le_bytes());
    }
    out[off0..off0 + 20].copy_from_slice(&inst);
    out[off1..off1 + 12].copy_from_slice(&sample);
    out[off2..off2 + 4].copy_from_slice(&(wave_off as u32).to_le_bytes());
    out[off2 + 4..off2 + 8].copy_from_slice(&(wave.len() as u32).to_le_bytes());
    for (i, &toff) in track_offsets.iter().enumerate() {
        let b = off4 + i * 16;
        out[b] = 127; // vol
        out[b + 1] = (((i as i8) - 4) * 16) as u8; // pan spread
        out[b + 2] = 0; // inst 0
        out[b + 3] = 0xFF; // no keymap
        out[b + 8..b + 12].copy_from_slice(&toff.to_le_bytes());
    }
    out[off6..off6 + track_blob.len()].copy_from_slice(&track_blob);
    out[wave_off..total].copy_from_slice(&wave);

    ZsndBank::parse(&out).unwrap()
}

fn main() {
    const TOTAL_FRAMES: usize = 44_100 * 10; // 10 seconds @ 44.1 kHz
    const CHUNK: usize = 1024;

    let bank = build_bench_bank();
    let cfg = RenderConfig {
        target_loops: 1000,
        max_seconds: 600.0,
        reverb_preset: ReverbPreset::Hall,
        ..RenderConfig::bgm_default()
    };

    // 1. Interleaved i16 (render_samples)
    let mut player = ZsndPlayer::new(bank, cfg).unwrap();
    let mut i16_buf = vec![0i16; CHUNK * 2];
    let t0 = Instant::now();
    let mut done = 0usize;
    while done < TOTAL_FRAMES {
        let n = (TOTAL_FRAMES - done).min(CHUNK);
        let got = player.render_samples(&mut i16_buf[..n * 2]).unwrap();
        black_box(&i16_buf[..got * 2]);
        if got == 0 {
            player.reset().unwrap();
        }
        done += got;
    }
    let dt_i16 = t0.elapsed().as_secs_f64();
    let rt_i16 = (TOTAL_FRAMES as f64 / 44_100.0) / dt_i16;
    let mfps_i16 = (TOTAL_FRAMES as f64 / dt_i16) / 1e6;

    // 2. StereoI16 frames (render_frames)
    player.reset().unwrap();
    let mut frame_buf = vec![StereoI16::default(); CHUNK];
    let t1 = Instant::now();
    let mut done = 0usize;
    while done < TOTAL_FRAMES {
        let n = (TOTAL_FRAMES - done).min(CHUNK);
        let got = player.render_frames(&mut frame_buf[..n]).unwrap();
        black_box(&frame_buf[..got]);
        if got == 0 {
            player.reset().unwrap();
        }
        done += got;
    }
    let dt_frames = t1.elapsed().as_secs_f64();
    let rt_frames = (TOTAL_FRAMES as f64 / 44_100.0) / dt_frames;
    let mfps_frames = (TOTAL_FRAMES as f64 / dt_frames) / 1e6;

    // 3. Planar f32 (render_f32_planar)
    player.reset().unwrap();
    let mut left = vec![0.0f32; CHUNK];
    let mut right = vec![0.0f32; CHUNK];
    let t2 = Instant::now();
    let mut done = 0usize;
    while done < TOTAL_FRAMES {
        let n = (TOTAL_FRAMES - done).min(CHUNK);
        let got = player
            .render_f32_planar(&mut left[..n], &mut right[..n])
            .unwrap();
        black_box(&left[..got]);
        black_box(&right[..got]);
        if got == 0 {
            player.reset().unwrap();
        }
        done += got;
    }
    let dt_planar = t2.elapsed().as_secs_f64();
    let rt_planar = (TOTAL_FRAMES as f64 / 44_100.0) / dt_planar;
    let mfps_planar = (TOTAL_FRAMES as f64 / dt_planar) / 1e6;

    // 4. Interleaved f32 (render_f32_interleaved)
    player.reset().unwrap();
    let mut f32_buf = vec![0.0f32; CHUNK * 2];
    let t3 = Instant::now();
    let mut done = 0usize;
    while done < TOTAL_FRAMES {
        let n = (TOTAL_FRAMES - done).min(CHUNK);
        let got = player
            .render_f32_interleaved(&mut f32_buf[..n * 2])
            .unwrap();
        black_box(&f32_buf[..got * 2]);
        if got == 0 {
            player.reset().unwrap();
        }
        done += got;
    }
    let dt_inter = t3.elapsed().as_secs_f64();
    let rt_inter = (TOTAL_FRAMES as f64 / 44_100.0) / dt_inter;
    let mfps_inter = (TOTAL_FRAMES as f64 / dt_inter) / 1e6;

    println!(
        "bench_zsnd (8-track ZTRK + Hall reverb, 10s @ 44.1kHz = {TOTAL_FRAMES} frames):\n\
         - render_samples (i16):     {:.2} ms ({:.2} Mf/s, {:.1}x RT)\n\
         - render_frames (StereoI16):{:.2} ms ({:.2} Mf/s, {:.1}x RT)\n\
         - render_f32_planar:        {:.2} ms ({:.2} Mf/s, {:.1}x RT)\n\
         - render_f32_interleaved:   {:.2} ms ({:.2} Mf/s, {:.1}x RT)",
        dt_i16 * 1000.0,
        mfps_i16,
        rt_i16,
        dt_frames * 1000.0,
        mfps_frames,
        rt_frames,
        dt_planar * 1000.0,
        mfps_planar,
        rt_planar,
        dt_inter * 1000.0,
        mfps_inter,
        rt_inter,
    );
}
