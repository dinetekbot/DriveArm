# V3 pilot on the three original circuits

The Kaggle pilot paired one sample from the original 84 demonstrations with one from the 13 accepted circuit laps per update. Training included three Orchard Park laps, two River Esses laps and four Harbour Steps laps. The following runs measure driving on training layouts, with one seed per checkpoint and layout. They do not establish generalization.

All five CUDA attempts used seed 21. Each ended off-road with zero teaching torque and zero joint-limit violations.

| Attempt | Progress | First tire exit | In lane | Mean center error | Wall time |
|---|---:|---:|---:|---:|---:|
| V3-100-easy-e53928 | 68.55 m (92.9%) | 46.600 s | 77.52% | 27.74 cm | 21m 06s |
| V3-200-easy-5475f4 | 28.10 m (38.1%) | 24.662 s | 74.25% | 26.19 cm | 8m 32s |
| V3-300-easy-a80623 | 27.48 m (37.2%) | 21.248 s | 78.19% | 26.02 cm | 8m 29s |
| V3-100-normal-03f1fe | 24.48 m (32.9%) | 20.206 s | 69.54% | 28.71 cm | 7m 08s |
| V3-100-hard-c122b7 | 23.63 m (43.7%) | 16.426 s | 54.89% | 40.24 cm | 6m 23s |

Progress includes driving after a lane exit. Compliance and error are calculated over different lengths of road because attempts stopped at different times. On Easy, V3-100 lasted longest before its first exit and travelled farthest overall. V3-100 finished zero of three circuits. Its large Easy progress gain did not repeat on Normal or Hard. Keep V2-7500 as the public default while testing.

The V3-100 Easy result came from the downloaded evaluation archive. The other four results came from the Kaggle console reports. All reported weight digests matched their training log entries. The step 180, 270 and 300 loss spikes warrant an audit of fifth-joint normalization before another training run. The observed checkpoint differences alone cannot establish a cause.
