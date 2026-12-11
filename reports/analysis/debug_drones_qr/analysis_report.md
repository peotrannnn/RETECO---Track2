# RETECO Track 2 — Analysis Report (`train`)

## Bảng 1 — So sánh tổng hợp các cấu hình

| Run ID | Split | Query Mode | Domains | Topics | nDCG@10 | MAP@10 | Recall@10 | MRR | P@10 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_bm25_raw` | train | - | 3 | 464 | 0.1340 | 0.0884 | 0.2137 | 0.1457 | 0.0461 |
| `train_bm25_qr` | train | qr | 1 | 104 | 0.2329 | 0.1516 | 0.3723 | 0.2554 | 0.0808 |
| `train_bm25_concat` | train | - | 3 | 464 | 0.3492 | 0.2610 | 0.4793 | 0.3872 | 0.1021 |

## Bảng 2 — Phân rã chi tiết

### Bảng 2a — Phân rã nDCG@10 theo Domain

| Domain | `train_bm25_raw` | `train_bm25_qr` | `train_bm25_concat` |
| :--- | ---: | ---: | ---: |
| `drones` | 0.1400 | 0.2329 | 0.3162 |
| **Macro-Average** | **0.1400** | **0.2329** | **0.3162** |

### Bảng 2b — Phân rã nDCG@10 theo Độ sâu Lượt thoại (T1..T5+)

| Turn Depth | `train_bm25_raw` | `train_bm25_qr` | `train_bm25_concat` |
| :--- | ---: | ---: | ---: |
| **T1** | 0.2382 | 0.2487 | 0.2382 |
| **T2** | 0.0702 | 0.1421 | 0.2669 |
| **T3** | 0.1428 | 0.3120 | 0.4309 |
| **T4** | 0.0538 | 0.1998 | 0.2951 |
| **T5+** | 0.1729 | 0.2627 | 0.3685 |

## Phân tích lỗi & Running Example

### Best Cases

#### Case 1: `drones` / `ex_2707_turn_4` (T4, delta=+0.6330)
- **Original Query (`T4`):** Do you happen to know which stick combo actually gets you into that menu on the Cetus X controller?
- **Conversation History:** Q: In drone flying, how do modern controllers stop two Cetus X drones from interfering with each other when flown together? A: Modern controllers for drones like the Cetus X use a frequency hopping protocol, which means they rapidly switch between different...
- **Query (`concat`):** Do you happen to know which stick combo actually gets you into that menu on the Cetus X controller? Conversation History: Q: In drone flying, how do modern controllers stop two Cetus X drones from interfering with each other when flown together? A: Modern c...
- **Query (`qr`):** What is the transmitter stick command combination to access the Betaflight OSD menu on the Cetus X drone controller?
- **nDCG@10:** `train_bm25_concat`: 0.1846 | `train_bm25_raw`: 0.0000 | `train_bm25_qr`: 0.8175
- **Gold Docs:** `drones_ex_2707_doc_1`, `drones_ex_2707_doc_3`

| Rank | `train_bm25_concat` | `train_bm25_raw` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `drones_ex_2707_doc_4` (105.1540) | `Drones_ex_2707_neg_9` (37.1795) | `drones_ex_2707_doc_3` (38.8169) **[GOLD]** |
| 2 | `Drones_ex_2707_neg_29` (96.2988) | `Drones_ex_2707_neg_5` (32.7462) | `Drones_ex_2707_neg_29` (38.4696) |
| 3 | `Drones_ex_2707_neg_32` (94.3499) | `Drones_ex_2707_neg_0` (32.1052) | `drones_ex_2616_google_neg_146` (37.8962) |
| 4 | `Drones_ex_2707_neg_5` (92.7553) | `Drones_ex_2707_neg_8` (30.6982) | `Drones_ex_2707_neg_32` (36.6062) |
| 5 | `Drones_ex_2728_neg_2` (92.6361) | `Drones_ex_2707_neg_2` (29.6594) | `Drones_ex_2707_neg_2` (36.2787) |

#### Case 2: `drones` / `ex_2811_turn_3` (T3, delta=+0.6131)
- **Original Query (`T3`):** Is hitting those faster update rates really that important for ExpressLRS, or could UART-only modules keep up?
- **Conversation History:** Q: In ExpressLRS receivers, what makes using SPI at high speeds better than using UART for communication? A: Using SPI for ExpressLRS receivers lets the RF chip connect directly to the flight controller’s main processor, instead of needing a separate microc...
- **Query (`concat`):** Is hitting those faster update rates really that important for ExpressLRS, or could UART-only modules keep up? Conversation History: Q: In ExpressLRS receivers, what makes using SPI at high speeds better than using UART for communication? A: Using SPI for E...
- **Query (`qr`):** Does achieving higher packet update rates in ExpressLRS receivers provide a significant performance advantage, or can UART-based communication modules maintain comparable responsiveness and latency?
- **nDCG@10:** `train_bm25_concat`: 0.0000 | `train_bm25_raw`: 0.0000 | `train_bm25_qr`: 0.6131
- **Gold Docs:** `drones_ex_2811_doc_3`, `drones_ex_2811_doc_4`

| Rank | `train_bm25_concat` | `train_bm25_raw` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `drones_ex_2811_doc_1` (100.7536) | `Drones_ex_2811_neg_27` (33.0560) | `drones_ex_2811_doc_3` (47.5710) **[GOLD]** |
| 2 | `Drones_ex_2811_neg_7` (99.3445) | `Drones_ex_2811_neg_13` (31.7528) | `Drones_ex_2811_neg_13` (44.2453) |
| 3 | `Drones_ex_2811_neg_13` (84.6037) | `Drones_ex_2707_neg_3` (28.5620) | `Drones_ex_2811_neg_2` (42.0945) |
| 4 | `Drones_ex_2707_neg_3` (72.3573) | `drones_ex_2616_google_neg_357` (26.7962) | `Drones_ex_2811_neg_33` (41.7885) |
| 5 | `Drones_ex_2811_neg_8` (69.7529) | `Drones_ex_2811_neg_26` (26.6556) | `Drones_ex_2811_neg_31` (41.5262) |

#### Case 3: `drones` / `ex_2492_turn_1` (T1, delta=+0.5000)
- **Original Query (`T1`):** In building a 450mm drone, what are the pros and cons of using an all-in-one flight controller versus separate components?
- **Query (`concat`):** In building a 450mm drone, what are the pros and cons of using an all-in-one flight controller versus separate components?
- **Query (`qr`):** pros and cons of all-in-one (AIO) flight controllers versus separate flight controller and ESC components for a 450mm drone build
- **nDCG@10:** `train_bm25_concat`: 0.0000 | `train_bm25_raw`: 0.0000 | `train_bm25_qr`: 0.5000
- **Gold Docs:** `drones_ex_2492_doc_0`

| Rank | `train_bm25_concat` | `train_bm25_raw` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `drones_ex_2492_google_neg_204` (27.4477) | `drones_ex_2492_google_neg_204` (27.4477) | `drones_ex_2492_google_neg_204` (36.5671) |
| 2 | `drones_ex_2492_google_neg_0` (26.4195) | `drones_ex_2492_google_neg_0` (26.4195) | `drones_ex_2492_google_neg_0` (34.0898) |
| 3 | `Drones_ex_2648_neg_14` (25.6387) | `Drones_ex_2648_neg_14` (25.6387) | `drones_ex_2492_doc_0` (33.8056) **[GOLD]** |
| 4 | `drones_ex_2648_google_neg_66` (24.9560) | `drones_ex_2648_google_neg_66` (24.9560) | `Drones_ex_2648_neg_21` (31.5323) |
| 5 | `drones_ex_2616_google_neg_261` (22.3030) | `drones_ex_2616_google_neg_261` (22.3030) | `drones_ex_2728_google_neg_498` (27.6719) |

### Worst Cases

#### Case 1: `drones` / `ex_2492_turn_3` (T3, delta=-1.0000)
- **Original Query (`T3`):** Is there a standard size for those mounting holes, or does it change depending on the frame?
- **Conversation History:** Q: In building a 450mm drone, what are the pros and cons of using an all-in-one flight controller versus separate components? A: For a 450mm drone, using an all-in-one flight controller can save space and make your build more compact, but it isn’t as robust...
- **Query (`concat`):** Is there a standard size for those mounting holes, or does it change depending on the frame? Conversation History: Q: In building a 450mm drone, what are the pros and cons of using an all-in-one flight controller versus separate components? A: For a 450mm d...
- **Query (`qr`):** What are the standard mounting hole sizes for flight controllers and ESCs in a 450mm drone frame, and do these dimensions vary by frame?
- **nDCG@10:** `train_bm25_concat`: 1.0000 | `train_bm25_raw`: 0.0000 | `train_bm25_qr`: 0.0000
- **Gold Docs:** `drones_ex_2492_doc_0`

| Rank | `train_bm25_concat` | `train_bm25_raw` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `drones_ex_2492_doc_0` (132.4716) **[GOLD]** | `drones_ex_2693_google_neg_532` (24.0137) | `drones_ex_2752_google_neg_410` (42.9645) |
| 2 | `Drones_ex_2648_neg_21` (102.5780) | `drones_ex_2728_google_neg_455` (23.4506) | `drones_ex_2492_google_neg_112` (42.8393) |
| 3 | `Drones_ex_2492_neg_5` (89.4034) | `drones_ex_2492_google_neg_4` (23.3366) | `drones_ex_2492_google_neg_95` (36.4844) |
| 4 | `Drones_ex_2492_neg_6` (82.7157) | `drones_ex_2271_google_neg_15` (23.1076) | `drones_ex_2492_google_neg_4` (30.2003) |
| 5 | `drones_ex_2271_google_neg_103` (80.7061) | `drones_ex_2616_google_neg_322` (22.9348) | `drones_ex_3025_google_neg_117` (28.9175) |

#### Case 2: `drones` / `ex_2913_turn_4` (T4, delta=-1.0000)
- **Original Query (`T4`):** What actually makes it tough for the military to use those big jammers out in the field?
- **Conversation History:** Q: In modern warfare, how do commercial drones still work effectively even when signal jamming is being used against them? A: Commercial drones can still work effectively even when jamming is used because it's actually pretty tough to jam them in practice....
- **Query (`concat`):** What actually makes it tough for the military to use those big jammers out in the field? Conversation History: Q: In modern warfare, how do commercial drones still work effectively even when signal jamming is being used against them? A: Commercial drones ca...
- **Query (`qr`):** What are the practical and technical challenges for the military in deploying large-scale signal jamming equipment in the field to counter drones?
- **nDCG@10:** `train_bm25_concat`: 1.0000 | `train_bm25_raw`: 0.0000 | `train_bm25_qr`: 0.0000
- **Gold Docs:** `drones_ex_2913_doc_1`

| Rank | `train_bm25_concat` | `train_bm25_raw` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `drones_ex_2913_doc_1` (99.5444) **[GOLD]** | `drones_ex_2913_google_neg_1` (24.1914) | `drones_ex_2913_google_neg_517` (39.2840) |
| 2 | `Drones_ex_2913_neg_3` (97.0462) | `drones_ex_2913_google_neg_356` (23.1468) | `Drones_ex_2248_neg_7` (31.4008) |
| 3 | `drones_ex_2913_doc_0` (93.9743) | `drones_ex_2424_google_neg_5` (22.4845) | `Drones_ex_2913_neg_4` (31.1861) |
| 4 | `Drones_ex_2248_neg_12` (91.1457) | `drones_ex_2913_google_neg_274` (21.6344) | `drones_ex_2913_google_neg_355` (29.7952) |
| 5 | `drones_ex_2913_google_neg_228` (88.6960) | `Drones_ex_2913_neg_11` (20.9961) | `Drones_ex_2248_neg_19` (29.2193) |

#### Case 3: `drones` / `ex_2913_turn_5` (T5+, delta=-0.8175)
- **Original Query (`T5`):** I wonder if jamming from farther away actually works, or does distance make it a lot less effective?
- **Conversation History:** Q: In modern warfare, how do commercial drones still work effectively even when signal jamming is being used against them? A: Commercial drones can still work effectively even when jamming is used because it's actually pretty tough to jam them in practice....
- **Query (`concat`):** I wonder if jamming from farther away actually works, or does distance make it a lot less effective? Conversation History: Q: In modern warfare, how do commercial drones still work effectively even when signal jamming is being used against them? A: Commerci...
- **Query (`qr`):** Does the distance between a signal jammer and a drone affect the effectiveness of electronic jamming in military field operations?
- **nDCG@10:** `train_bm25_concat`: 0.8175 | `train_bm25_raw`: 0.0000 | `train_bm25_qr`: 0.0000
- **Gold Docs:** `drones_ex_2913_doc_0`, `drones_ex_2913_doc_1`

| Rank | `train_bm25_concat` | `train_bm25_raw` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `drones_ex_2913_doc_1` (110.9541) **[GOLD]** | `drones_ex_2787_google_neg_244` (25.4236) | `Drones_ex_2248_neg_10` (41.0502) |
| 2 | `drones_ex_2787_google_neg_244` (97.6356) | `drones_ex_2582_google_neg_154` (25.2661) | `drones_ex_2913_google_neg_356` (37.7148) |
| 3 | `Drones_ex_2913_neg_3` (94.2321) | `drones_ex_2324_google_neg_779` (24.5506) | `drones_ex_2913_google_neg_75` (37.6729) |
| 4 | `drones_ex_2913_google_neg_11` (92.6725) | `Drones_ex_2582_neg_4` (24.3120) | `Drones_ex_2913_neg_9` (36.6554) |
| 5 | `drones_ex_2913_google_neg_228` (92.0287) | `drones_ex_2787_google_neg_238` (22.6984) | `drones_ex_2424_google_neg_217` (33.8309) |

### Running Example Candidates (turn_id >= 2)

#### Case 1: `drones` / `ex_2707_turn_4` (T4, delta=+0.6330)
- **Original Query (`T4`):** Do you happen to know which stick combo actually gets you into that menu on the Cetus X controller?
- **Conversation History:** Q: In drone flying, how do modern controllers stop two Cetus X drones from interfering with each other when flown together? A: Modern controllers for drones like the Cetus X use a frequency hopping protocol, which means they rapidly switch between different...
- **Query (`concat`):** Do you happen to know which stick combo actually gets you into that menu on the Cetus X controller? Conversation History: Q: In drone flying, how do modern controllers stop two Cetus X drones from interfering with each other when flown together? A: Modern c...
- **Query (`qr`):** What is the transmitter stick command combination to access the Betaflight OSD menu on the Cetus X drone controller?
- **nDCG@10:** `train_bm25_concat`: 0.1846 | `train_bm25_raw`: 0.0000 | `train_bm25_qr`: 0.8175
- **Gold Docs:** `drones_ex_2707_doc_1`, `drones_ex_2707_doc_3`

| Rank | `train_bm25_concat` | `train_bm25_raw` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `drones_ex_2707_doc_4` (105.1540) | `Drones_ex_2707_neg_9` (37.1795) | `drones_ex_2707_doc_3` (38.8169) **[GOLD]** |
| 2 | `Drones_ex_2707_neg_29` (96.2988) | `Drones_ex_2707_neg_5` (32.7462) | `Drones_ex_2707_neg_29` (38.4696) |
| 3 | `Drones_ex_2707_neg_32` (94.3499) | `Drones_ex_2707_neg_0` (32.1052) | `drones_ex_2616_google_neg_146` (37.8962) |
| 4 | `Drones_ex_2707_neg_5` (92.7553) | `Drones_ex_2707_neg_8` (30.6982) | `Drones_ex_2707_neg_32` (36.6062) |
| 5 | `Drones_ex_2728_neg_2` (92.6361) | `Drones_ex_2707_neg_2` (29.6594) | `Drones_ex_2707_neg_2` (36.2787) |

#### Case 2: `drones` / `ex_2811_turn_3` (T3, delta=+0.6131)
- **Original Query (`T3`):** Is hitting those faster update rates really that important for ExpressLRS, or could UART-only modules keep up?
- **Conversation History:** Q: In ExpressLRS receivers, what makes using SPI at high speeds better than using UART for communication? A: Using SPI for ExpressLRS receivers lets the RF chip connect directly to the flight controller’s main processor, instead of needing a separate microc...
- **Query (`concat`):** Is hitting those faster update rates really that important for ExpressLRS, or could UART-only modules keep up? Conversation History: Q: In ExpressLRS receivers, what makes using SPI at high speeds better than using UART for communication? A: Using SPI for E...
- **Query (`qr`):** Does achieving higher packet update rates in ExpressLRS receivers provide a significant performance advantage, or can UART-based communication modules maintain comparable responsiveness and latency?
- **nDCG@10:** `train_bm25_concat`: 0.0000 | `train_bm25_raw`: 0.0000 | `train_bm25_qr`: 0.6131
- **Gold Docs:** `drones_ex_2811_doc_3`, `drones_ex_2811_doc_4`

| Rank | `train_bm25_concat` | `train_bm25_raw` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `drones_ex_2811_doc_1` (100.7536) | `Drones_ex_2811_neg_27` (33.0560) | `drones_ex_2811_doc_3` (47.5710) **[GOLD]** |
| 2 | `Drones_ex_2811_neg_7` (99.3445) | `Drones_ex_2811_neg_13` (31.7528) | `Drones_ex_2811_neg_13` (44.2453) |
| 3 | `Drones_ex_2811_neg_13` (84.6037) | `Drones_ex_2707_neg_3` (28.5620) | `Drones_ex_2811_neg_2` (42.0945) |
| 4 | `Drones_ex_2707_neg_3` (72.3573) | `drones_ex_2616_google_neg_357` (26.7962) | `Drones_ex_2811_neg_33` (41.7885) |
| 5 | `Drones_ex_2811_neg_8` (69.7529) | `Drones_ex_2811_neg_26` (26.6556) | `Drones_ex_2811_neg_31` (41.5262) |

#### Case 3: `drones` / `ex_2728_turn_2` (T2, delta=+0.3869)
- **Original Query (`T2`):** Oh, is SBUS just for controlling the drone, not for video signals on this board?
- **Conversation History:** Q: In MINI F7 flight controllers, how does using pit mode with the VTX switch help stop the VTX from overheating when the drone isn’t flying? A: Using pit mode with the VTX switch on a MINI F7 flight controller drops the video transmitter’s output power to...
- **Query (`concat`):** Oh, is SBUS just for controlling the drone, not for video signals on this board? Conversation History: Q: In MINI F7 flight controllers, how does using pit mode with the VTX switch help stop the VTX from overheating when the drone isn’t flying? A: Using pit...
- **Query (`qr`):** Does the SBUS protocol on the MINI F7 flight controller only handle control signals (RC input) and not video signals (VTX)?
- **nDCG@10:** `train_bm25_concat`: 0.0000 | `train_bm25_raw`: 0.0000 | `train_bm25_qr`: 0.3869
- **Gold Docs:** `drones_ex_2728_doc_5`

| Rank | `train_bm25_concat` | `train_bm25_raw` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `drones_ex_2728_doc_0` (82.0442) | `drones_ex_2728_google_neg_424` (23.5041) | `drones_ex_2728_google_neg_194` (40.2876) |
| 2 | `Drones_ex_2728_neg_1` (74.6698) | `drones_ex_2782_google_neg_7` (20.6381) | `Drones_ex_2728_neg_16` (38.7148) |
| 3 | `drones_ex_2728_google_neg_1` (72.5963) | `drones_ex_2728_google_neg_194` (20.5625) | `Drones_ex_2728_neg_15` (35.0744) |
| 4 | `Drones_ex_2728_neg_2` (70.5331) | `drones_ex_2782_google_neg_5` (19.5940) | `drones_ex_2707_google_neg_11` (34.3405) |
| 5 | `Drones_ex_2728_neg_16` (64.8458) | `drones_ex_2492_google_neg_108` (19.5930) | `drones_ex_2728_doc_5` (32.7782) **[GOLD]** |
