# Full CCTV Scan Report — Real-World Dataset (7 Clips)

**Recorded:** 2026-10-22  
**Source:** local CCTV dataset (not committed to the repository)  
**Streams & codecs:** CCTV 2688×1520 (4MP) & 1280×960 @ 8.0 FPS  
**Total clips:** 7 (about 29 minutes in total)  
**Snapshots saved with bounding boxes:** 30 (`eval/scan_reports/snapshots/`)

---

## 📊 Per-Clip Summary

| # | Video file | Duration | Location | Alerts | Breakdown | Initial assessment |
|---|---|---|---|---|---|---|
| 1 | `E1-Hall 2.mp4` | 0.8 min | E1 hallway (view 2) | **0** | - | ✅ **Clean pass**: no false alarms |
| 2 | `D1-Stair-FL2 2.mp4` | 2.5 min | 2nd-floor stairs (view 2) | **6** | Pose SOS: 6 | ✅ Raised-hands SOS detected / no false falls |
| 3 | `D1-Stair-FL2 1.mp4` | 3.5 min | 2nd-floor stairs (view 1) | **2** | Pose SOS: 1, Fall: 1 | ✅ Pose SOS at 30s and a fall on the stairs at 145s |
| 4 | `E1-Hall 1.mp4` | 3.0 min | E1 hallway (view 1) | **3** | Fall: 3 | ✅ Three falls in the hallway (28s, 110s, 148s) |
| 5 | `D1-1st-Floor.mp4` | 1.5 min | 1st floor | **7** | Pose SOS: 1, Fall: 6 | ⚠️ The fall at ~45s alerted 3 times because the track ID switched |
| 6 | `C1-FL1-Lift.avi` | 7.1 min | 1st-floor lift lobby | **8** | Pose SOS: 4, Fall: 4 | ✅ Pose SOS at 136s, 138s, 210s, 215s; falls at 121s and 318s–327s |
| 7 | `D1-Carpark.mp4` | 10.7 min | Car park | **4** | Pose SOS: 4 | ✅ Four Pose SOS events in the car park (48s, 170s, 288s, 343s) |
| **Total** | **7 clips** | **~29 min** | | **30 alerts** | **Pose SOS: 16, Fall: 14** | |

---

## 🔍 All 30 Events (Chronological Detail)

### 1. `C1-FL1-Lift.avi` (8 events)
* `121.3s` — **FALL** `[tid=11]` angle=90° (image: `fall_tid11_121s.jpg`)
* `136.3s` — **POSE SOS** `[tid=13]` held=2.5s (image: `pose_sos_tid13_136s.jpg`)
* `138.1s` — **POSE SOS** `[tid=12]` held=2.5s (image: `pose_sos_tid12_138s.jpg`)
* `210.1s` — **POSE SOS** `[tid=0]` held=2.5s (image: `pose_sos_tid0_210s.jpg`)
* `215.1s` — **POSE SOS** `[tid=12]` held=2.5s (image: `pose_sos_tid12_215s.jpg`)
* `318.1s` — **FALL** `[tid=9]` angle=4° (image: `fall_tid9_318s.jpg`)
* `319.1s` — **FALL** `[tid=13]` angle=8° (image: `fall_tid13_319s.jpg`)
* `327.4s` — **FALL** `[tid=23]` angle=7° (image: `fall_tid23_327s.jpg`)

### 2. `D1-1st-Floor.mp4` (7 events)
* `17.5s` — **FALL** `[tid=2]` angle=3° (image: `fall_tid2_17s.jpg`)
* `45.6s` — **POSE SOS** `[tid=2]` held=2.5s (image: `pose_sos_tid2_45s.jpg`)
* `45.9s` — **FALL** `[tid=1]` angle=16° (image: `fall_tid1_45s.jpg`)
* `46.3s` — **FALL** `[tid=17]` angle=19° (image: `fall_tid17_46s.jpg`) *(ID switched from tid=1)*
* `48.0s` — **FALL** `[tid=18]` angle=14° (image: `fall_tid18_48s.jpg`) *(ID switched from tid=1)*
* `80.9s` — **FALL** `[tid=27]` angle=40° (image: `fall_tid27_80s.jpg`)
* `84.8s` — **FALL** `[tid=29]` angle=17° (image: `fall_tid29_84s.jpg`)

### 3. `D1-Carpark.mp4` (4 events)
* `48.1s` — **POSE SOS** `[tid=11]` held=3.0s (image: `pose_sos_tid11_48s.jpg`)
* `170.0s` — **POSE SOS** `[tid=27]` held=2.5s (image: `pose_sos_tid27_170s.jpg`)
* `288.2s` — **POSE SOS** `[tid=56]` held=2.5s (image: `pose_sos_tid56_288s.jpg`)
* `343.9s` — **POSE SOS** `[tid=72]` held=2.5s (image: `pose_sos_tid72_343s.jpg`)

### 4. `D1-Stair-FL2 1.mp4` (2 events)
* `30.4s` — **POSE SOS** `[tid=0]` held=2.8s (image: `pose_sos_tid0_30s.jpg`)
* `145.7s` — **FALL** `[tid=0]` angle=39° (image: `fall_tid0_145s.jpg`)

### 5. `D1-Stair-FL2 2.mp4` (6 events)
* `23.4s` — **POSE SOS** `[tid=4]` held=2.5s (image: `pose_sos_tid4_23s.jpg`)
* `23.6s` — **POSE SOS** `[tid=3]` held=2.5s (image: `pose_sos_tid3_23s.jpg`)
* `28.9s` — **POSE SOS** `[tid=6]` held=2.5s (image: `pose_sos_tid6_28s.jpg`)
* `43.0s` — **POSE SOS** `[tid=11]` held=2.5s (image: `pose_sos_tid11_42s.jpg`)
* `114.3s` — **POSE SOS** `[tid=11]` held=2.8s (image: `pose_sos_tid11_114s.jpg`)
* `114.6s` — **POSE SOS** `[tid=3]` held=2.5s (image: `pose_sos_tid3_114s.jpg`)

### 6. `E1-Hall 1.mp4` (3 events)
* `28.9s` — **FALL** `[tid=4]` angle=15° (image: `fall_tid4_28s.jpg`)
* `110.5s` — **FALL** `[tid=5]` angle=35° (image: `fall_tid5_110s.jpg`)
* `148.9s` — **FALL** `[tid=4]` angle=21° (image: `fall_tid4_148s.jpg`)

### 7. `E1-Hall 2.mp4` (0 events)
* *Clean pass — no false alarms*
