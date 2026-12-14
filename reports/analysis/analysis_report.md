# RETECO Track 2 — Analysis Report (`dev`)

## Bảng 1 — So sánh tổng hợp các cấu hình

| Run ID | Split | Query Mode | Domains | Topics | nDCG@10 | MAP@10 | Recall@10 | MRR | P@10 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev_bm25_raw` | dev | raw | 11 | 858 | 0.1827 | 0.1358 | 0.2794 | 0.1862 | 0.0475 |
| `dev_bm25_concat` | dev | concat | 11 | 858 | 0.4379 | 0.3613 | 0.5631 | 0.4623 | 0.1015 |
| `dev_bm25_qr` | dev | qr | 11 | 858 | 0.3710 | 0.2928 | 0.5165 | 0.3805 | 0.0929 |
| `dev_dense_concat` | dev | concat | 11 | 858 | 0.4208 | 0.3246 | 0.6115 | 0.4134 | 0.1185 |
| `dev_dense_qr` | dev | qr | 11 | 858 | 0.4585 | 0.3643 | 0.6369 | 0.4558 | 0.1231 |
| `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | dev | concat | 11 | 858 | 0.5146 | 0.4160 | 0.7073 | 0.5063 | 0.1330 |
| `dev_fuse_bm25_concat_dense_qr_a0.5_k10` | dev | concat | 11 | 858 | 0.5173 | 0.4190 | 0.7067 | 0.5107 | 0.1310 |

## Bảng 2 — Phân rã chi tiết

### Bảng 2a — Phân rã nDCG@10 theo Domain

| Domain | `dev_bm25_raw` | `dev_bm25_concat` | `dev_bm25_qr` | `dev_dense_concat` | `dev_dense_qr` | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | `dev_fuse_bm25_concat_dense_qr_a0.5_k10` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `biology` | 0.2034 | 0.6065 | 0.5983 | 0.4120 | 0.5558 | 0.6798 | 0.6795 |
| `drones` | 0.1695 | 0.2954 | 0.2775 | 0.2943 | 0.3729 | 0.4038 | 0.3867 |
| `earth_science` | 0.2195 | 0.6264 | 0.5119 | 0.4318 | 0.4926 | 0.6141 | 0.6507 |
| `economics` | 0.1629 | 0.4739 | 0.3203 | 0.4548 | 0.4607 | 0.5328 | 0.5516 |
| `hardware` | 0.1605 | 0.3378 | 0.2348 | 0.3173 | 0.3445 | 0.4063 | 0.4147 |
| `law` | 0.1147 | 0.3437 | 0.2773 | 0.3725 | 0.3787 | 0.4111 | 0.4087 |
| `medicalsciences` | 0.1168 | 0.1730 | 0.2536 | 0.5128 | 0.5300 | 0.4010 | 0.3339 |
| `politics` | 0.1514 | 0.3219 | 0.2960 | 0.5100 | 0.4952 | 0.4626 | 0.4232 |
| `psychology` | 0.2596 | 0.5726 | 0.4650 | 0.4823 | 0.5153 | 0.6165 | 0.6379 |
| `robotics` | 0.1574 | 0.5123 | 0.3784 | 0.3316 | 0.3671 | 0.5259 | 0.5775 |
| `sustainable_living` | 0.2938 | 0.5531 | 0.4677 | 0.5091 | 0.5307 | 0.6071 | 0.6261 |
| **Macro-Average** | **0.1827** | **0.4379** | **0.3710** | **0.4208** | **0.4585** | **0.5146** | **0.5173** |

### Bảng 2b — Phân rã nDCG@10 theo Độ sâu Lượt thoại (T1..T5+)

| Turn Depth | `dev_bm25_raw` | `dev_bm25_concat` | `dev_bm25_qr` | `dev_dense_concat` | `dev_dense_qr` | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | `dev_fuse_bm25_concat_dense_qr_a0.5_k10` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **T1** | 0.2613 | 0.2613 | 0.3205 | 0.4504 | 0.4548 | 0.4562 | 0.4274 |
| **T2** | 0.1799 | 0.4985 | 0.3955 | 0.4153 | 0.4564 | 0.5409 | 0.5600 |
| **T3** | 0.1572 | 0.5084 | 0.4052 | 0.3904 | 0.4546 | 0.5298 | 0.5502 |
| **T4** | 0.1305 | 0.5039 | 0.3865 | 0.4419 | 0.4777 | 0.5552 | 0.5666 |
| **T5+** | 0.1144 | 0.4364 | 0.3073 | 0.3856 | 0.4349 | 0.4716 | 0.5213 |

## Phân tích lỗi & Running Example

### Best Cases

#### Case 1: `hardware` / `ex_10266_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** Would switching to an NVMe actually make my code build faster, or is the CPU still the main thing?
- **Conversation History:** Q: In laptop upgrades, does adding a SATA SSD make more sense than replacing my NVMe SSD for balancing cost and storage? A: If you're looking to balance cost and storage for your laptop upgrade, adding a SATA SSD can make a lot of sense, especially since SA...
- **Query (`concat`):** Would switching to an NVMe actually make my code build faster, or is the CPU still the main thing? Conversation History: Q: In laptop upgrades, does adding a SATA SSD make more sense than replacing my NVMe SSD for balancing cost and storage? A: If you're lo...
- **Query (`qr`):** Would upgrading to an NVMe SSD instead of a SATA SSD improve software code build times, or is the CPU the primary bottleneck for compilation performance?
- **nDCG@10:** `dev_bm25_concat`: 0.0000 | `dev_bm25_raw`: 0.0000 | `dev_bm25_qr`: 1.0000 | `dev_dense_concat`: 1.0000 | `dev_dense_qr`: 1.0000 | `dev_fuse_bm25_concat_dense_qr_a0.4_k10`: 1.0000 | `dev_fuse_bm25_concat_dense_qr_a0.5_k10`: 1.0000
- **Gold Docs:** `hardwarerecs_ex_10266_doc_0`

| Rank | `dev_bm25_concat` | `dev_bm25_raw` | `dev_bm25_qr` | `dev_dense_concat` | `dev_dense_qr` | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | `dev_fuse_bm25_concat_dense_qr_a0.5_k10` |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `hardware_ex_10266_neg_3` (65.6815) | `hardware_ex_10266_google_neg_646` (20.9062) | `hardwarerecs_ex_10266_doc_0` (35.0803) **[GOLD]** | `hardwarerecs_ex_10266_doc_0` (0.7199) **[GOLD]** | `hardwarerecs_ex_10266_doc_0` (0.7009) **[GOLD]** | `hardwarerecs_ex_10266_doc_0` (0.0736) **[GOLD]** | `hardwarerecs_ex_10266_doc_0` (0.0693) **[GOLD]** |
| 2 | `hardwarerecs_ex_9102_doc_3` (61.6202) | `hardware_ex_17938_google_neg_57` (20.1321) | `hardware_ex_10266_neg_9` (32.7079) | `hardware_ex_10266_google_neg_237` (0.6216) | `hardware_ex_10266_google_neg_415` (0.5223) | `hardware_ex_10266_google_neg_415` (0.0587) | `hardware_ex_10266_google_neg_415` (0.0525) |
| 3 | `hardware_ex_10266_google_neg_36` (60.7095) | `hardware_ex_19043_google_neg_375` (19.7196) | `hardware_ex_10266_google_neg_422` (29.9767) | `hardware_ex_10266_google_neg_301` (0.5972) | `hardware_ex_10266_google_neg_237` (0.5188) | `hardware_ex_10266_google_neg_237` (0.0483) | `hardware_ex_10266_neg_3` (0.0515) |
| 4 | `hardware_ex_19043_google_neg_47` (60.6058) | `hardware_ex_17938_google_neg_191` (19.6280) | `hardware_ex_10266_google_neg_54` (29.9469) | `hardware_ex_10266_google_neg_415` (0.5954) | `hardware_ex_10266_google_neg_387` (0.5106) | `hardware_ex_10266_google_neg_311` (0.0454) | `hardware_ex_10266_google_neg_311` (0.0490) |
| 5 | `hardware_ex_10266_google_neg_311` (60.2118) | `hardware_ex_9549_google_neg_201` (19.3901) | `hardware_ex_10266_neg_12` (28.9587) | `hardware_ex_10266_google_neg_417` (0.5942) | `hardware_ex_18936_google_neg_498` (0.5080) | `hardware_ex_10266_neg_3` (0.0436) | `hardwarerecs_ex_9102_doc_3` (0.0448) |

#### Case 2: `politics` / `ex_90729_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** What happens if Ukraine thinks the US broke the rules—can they actually take them to court or not?
- **Conversation History:** Q: In Ukraine's mineral negotiations, how might giving the US first rights on contracts impact Ukraine's deals with other countries? A: If Ukraine gives the US first rights on contracts for minerals, it means the US gets to decide if it wants to buy or cont...
- **Query (`concat`):** What happens if Ukraine thinks the US broke the rules—can they actually take them to court or not? Conversation History: Q: In Ukraine's mineral negotiations, how might giving the US first rights on contracts impact Ukraine's deals with other countries? A:...
- **Query (`qr`):** Can Ukraine legally sue the United States in court for breach of contract or violation of terms regarding first rights on mineral resource contracts?
- **nDCG@10:** `dev_bm25_concat`: 0.0000 | `dev_bm25_raw`: 0.0000 | `dev_bm25_qr`: 0.3333 | `dev_dense_concat`: 0.5000 | `dev_dense_qr`: 1.0000 | `dev_fuse_bm25_concat_dense_qr_a0.4_k10`: 1.0000 | `dev_fuse_bm25_concat_dense_qr_a0.5_k10`: 1.0000
- **Gold Docs:** `politics_ex_90729_doc_6`

| Rank | `dev_bm25_concat` | `dev_bm25_raw` | `dev_bm25_qr` | `dev_dense_concat` | `dev_dense_qr` | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | `dev_fuse_bm25_concat_dense_qr_a0.5_k10` |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `politics_ex_90729_neg_2` (71.1358) | `politics_ex_93394_neg_30` (26.3710) | `politics_ex_89752_google_neg_6` (35.6784) | `politics_ex_90729_neg_73` (0.5159) | `politics_ex_90729_doc_6` (0.3917) **[GOLD]** | `politics_ex_90729_doc_6` (0.0736) **[GOLD]** | `politics_ex_90729_doc_6` (0.0693) **[GOLD]** |
| 2 | `politics_ex_93394_neg_12` (56.8206) | `politics_ex_93394_google_neg_214` (26.1585) | `politics_ex_89752_google_neg_376` (30.3757) | `politics_ex_90729_doc_5` (0.5130) | `politics_ex_90729_doc_5` (0.3791) | `politics_ex_90729_neg_6` (0.0557) | `politics_ex_90729_neg_6` (0.0540) |
| 3 | `politics_ex_90729_neg_8` (55.5267) | `politics_ex_91207_neg_16` (24.5691) | `politics_ex_90729_neg_75` (27.7225) | `politics_ex_90729_doc_6` (0.5126) **[GOLD]** | `politics_ex_90729_doc_0` (0.3660) | `politics_ex_90729_doc_5` (0.0542) | `politics_ex_90729_neg_2` (0.0518) |
| 4 | `politics_ex_90729_neg_55` (54.3013) | `politics_ex_91144_doc_3` (23.6307) | `politics_ex_90729_neg_6` (26.2619) | `politics_ex_90729_neg_72` (0.5089) | `politics_ex_90729_neg_73` (0.3657) | `politics_ex_90729_doc_0` (0.0488) | `politics_ex_90729_neg_55` (0.0509) |
| 5 | `politics_ex_90729_neg_0` (53.7251) | `politics_ex_91493_google_neg_0` (23.2365) | `politics_ex_88698_google_neg_55` (25.6609) | `politics_ex_90729_neg_23` (0.5069) | `politics_ex_90729_doc_4` (0.3607) | `politics_ex_90729_neg_55` (0.0468) | `politics_ex_90729_doc_5` (0.0469) |

### Worst Cases

#### Case 1: `earth_science` / `9_turn_6` (T5+, delta=-0.6667)
- **Original Query (`T6`):** Is that why some people think the solstice should actually count as the middle of summer instead of the start?
- **Conversation History:** Q: In seasonal calendars, how do earlier summer starts in Celtic and Chinese traditions shape their Midsummer festivals? A: In Celtic and Chinese traditions, summer actually starts earlier than what we're used to in the modern astronomical calendar. For exa...
- **Query (`concat`):** Is that why some people think the solstice should actually count as the middle of summer instead of the start? Conversation History: Q: In seasonal calendars, how do earlier summer starts in Celtic and Chinese traditions shape their Midsummer festivals? A:...
- **Query (`qr`):** Does seasonal lag and the difference in how land and ocean hold heat contribute to the perspective that the summer solstice should be considered the middle of summer rather than the start?
- **nDCG@10:** `dev_bm25_concat`: 1.0000 | `dev_bm25_raw`: 0.2891 | `dev_bm25_qr`: 0.0000 | `dev_dense_concat`: 0.0000 | `dev_dense_qr`: 0.0000 | `dev_fuse_bm25_concat_dense_qr_a0.4_k10`: 0.0000 | `dev_fuse_bm25_concat_dense_qr_a0.5_k10`: 0.3333
- **Gold Docs:** `start_of_a_season/Season3.txt`

| Rank | `dev_bm25_concat` | `dev_bm25_raw` | `dev_bm25_qr` | `dev_dense_concat` | `dev_dense_qr` | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | `dev_fuse_bm25_concat_dense_qr_a0.5_k10` |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `start_of_a_season/Season3.txt` (203.8836) **[GOLD]** | `meteorological_versus_astronomical_seasons/Season3_13.txt` (48.6666) | `meteorological_versus_astronomical_seasons/Season2_31.txt` (84.1842) | `start_of_a_season/twice_begin_season5_1489.txt` (0.5870) | `meteorological_versus_astronomical_seasons/Season2_31.txt` (0.5632) | `meteorological_versus_astronomical_seasons/Season2_31.txt` (0.0712) | `meteorological_versus_astronomical_seasons/Season2_31.txt` (0.0663) |
| 2 | `colder_march/Seasonal_lag1.txt` (185.5046) | `meteorological_versus_astronomical_seasons/meteorological_versus_astronomical_seasons3.txt` (43.6429) | `colder_march/Seasonal_lag2.txt` (81.5111) | `start_of_a_season/twice_begin_season5_1487.txt` (0.5868) | `colder_winter_after_solstice/Season2_11.txt` (0.5438) | `colder_winter_after_solstice/Season2_11.txt` (0.0629) | `colder_march/Seasonal_lag1.txt` (0.0644) |
| 3 | `colder_winter_after_solstice/Seasonal_lag1.txt` (185.5046) | `colder_winter_after_solstice/Season3_15.txt` (41.6696) | `colder_winter_after_solstice/Seasonal_lag2.txt` (81.5111) | `meteorological_versus_astronomical_seasons/Season2_31.txt` (0.5781) | `start_of_a_season/Seasonal_lag1_2.txt` (0.5104) | `colder_march/Seasonal_lag1.txt` (0.0606) | `colder_march/Seasonal_lag2.txt` (0.0611) |
| 4 | `meteorological_versus_astronomical_seasons/meteorological_versus_astronomical_seasons3.txt` (182.6020) | `start_of_a_season/twice_begin_season5_1936.txt` (41.0805) | `colder_march/Seasonal_lag1.txt` (79.3278) | `start_of_a_season/twice_begin_season5_1847.txt` (0.5684) | `start_of_a_season/Seasonal_lag2_0.txt` (0.5067) | `colder_march/Seasonal_lag2.txt` (0.0600) | `colder_winter_after_solstice/Seasonal_lag1.txt` (0.0602) |
| 5 | `colder_march/Seasonal_lag2.txt` (173.3055) | `meteorological_versus_astronomical_seasons/Season3_24.txt` (39.3391) | `colder_winter_after_solstice/Seasonal_lag1.txt` (79.3278) | `meteorological_versus_astronomical_seasons/Season3_23.txt` (0.5482) | `meteorological_versus_astronomical_seasons/Season3_23.txt` (0.5046) | `colder_winter_after_solstice/Seasonal_lag1.txt` (0.0569) | `colder_winter_after_solstice/Season2_11.txt` (0.0578) |

#### Case 2: `law` / `ex_111150_turn_2` (T2, delta=-0.6667)
- **Original Query (`T2`):** Is it that trademarks mainly stop others from using certain names, while copyright deals more with creative stuff?
- **Conversation History:** Q: In intellectual property, what rights does copyright actually give compared to rights you might get from contracts or trademarks? A: Copyright gives the creator of an original work exclusive rights to that work, usually for a limited time. This means you...
- **Query (`concat`):** Is it that trademarks mainly stop others from using certain names, while copyright deals more with creative stuff? Conversation History: Q: In intellectual property, what rights does copyright actually give compared to rights you might get from contracts or...
- **Query (`qr`):** Do trademarks primarily prevent the unauthorized use of brand names and logos, whereas copyright protects original creative works and the specific expression of ideas?
- **nDCG@10:** `dev_bm25_concat`: 1.0000 | `dev_bm25_raw`: 0.0000 | `dev_bm25_qr`: 0.0000 | `dev_dense_concat`: 0.0000 | `dev_dense_qr`: 0.0000 | `dev_fuse_bm25_concat_dense_qr_a0.4_k10`: 0.2891 | `dev_fuse_bm25_concat_dense_qr_a0.5_k10`: 0.3333
- **Gold Docs:** `law_ex_111150_doc_0`

| Rank | `dev_bm25_concat` | `dev_bm25_raw` | `dev_bm25_qr` | `dev_dense_concat` | `dev_dense_qr` | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | `dev_fuse_bm25_concat_dense_qr_a0.5_k10` |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `law_ex_111150_doc_0` (92.8360) **[GOLD]** | `law_ex_111150_google_neg_488` (34.1176) | `law_ex_111149_google_neg_225` (64.2672) | `law_ex_111149_google_neg_233` (0.6185) | `law_ex_111149_google_neg_225` (0.5655) | `law_ex_111149_google_neg_225` (0.0756) | `law_ex_111150_google_neg_298` (0.0742) |
| 2 | `law_ex_111150_google_neg_645` (90.4585) | `law_ex_111149_google_neg_196` (29.5118) | `law_ex_111150_google_neg_205` (60.2967) | `law_ex_111149_google_neg_225` (0.6168) | `law_ex_111149_google_neg_196` (0.5570) | `law_ex_111150_google_neg_298` (0.0736) | `law_ex_111149_google_neg_225` (0.0718) |
| 3 | `law_ex_111150_google_neg_298` (90.3467) | `law_ex_111149_google_neg_89` (28.1562) | `law_ex_111150_google_neg_255` (58.1583) | `law_ex_111150_google_neg_488` (0.6154) | `law_ex_111150_google_neg_488` (0.5149) | `law_ex_111150_google_neg_488` (0.0712) | `law_ex_111150_google_neg_488` (0.0697) |
| 4 | `law_ex_111150_google_neg_506` (88.3603) | `law_ex_111150_google_neg_256` (26.2908) | `law_ex_111150_google_neg_647` (56.3959) | `law_ex_111149_google_neg_196` (0.6038) | `law_ex_111150_google_neg_298` (0.5032) | `law_ex_111149_google_neg_196` (0.0598) | `law_ex_111150_google_neg_647` (0.0544) |
| 5 | `law_ex_111150_google_neg_205` (87.8874) | `law_ex_105244_google_neg_94` (26.1388) | `law_ex_111150_google_neg_488` (55.4503) | `law_ex_111150_google_neg_242` (0.5854) | `law_ex_111149_google_neg_226` (0.4999) | `law_ex_111150_google_neg_647` (0.0535) | `law_ex_111149_google_neg_196` (0.0539) |

### Running Example Candidates (turn_id >= 2)

#### Case 1: `politics` / `ex_90729_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** What happens if Ukraine thinks the US broke the rules—can they actually take them to court or not?
- **Conversation History:** Q: In Ukraine's mineral negotiations, how might giving the US first rights on contracts impact Ukraine's deals with other countries? A: If Ukraine gives the US first rights on contracts for minerals, it means the US gets to decide if it wants to buy or cont...
- **Query (`concat`):** What happens if Ukraine thinks the US broke the rules—can they actually take them to court or not? Conversation History: Q: In Ukraine's mineral negotiations, how might giving the US first rights on contracts impact Ukraine's deals with other countries? A:...
- **Query (`qr`):** Can Ukraine legally sue the United States in court for breach of contract or violation of terms regarding first rights on mineral resource contracts?
- **nDCG@10:** `dev_bm25_concat`: 0.0000 | `dev_bm25_raw`: 0.0000 | `dev_bm25_qr`: 0.3333 | `dev_dense_concat`: 0.5000 | `dev_dense_qr`: 1.0000 | `dev_fuse_bm25_concat_dense_qr_a0.4_k10`: 1.0000 | `dev_fuse_bm25_concat_dense_qr_a0.5_k10`: 1.0000
- **Gold Docs:** `politics_ex_90729_doc_6`

| Rank | `dev_bm25_concat` | `dev_bm25_raw` | `dev_bm25_qr` | `dev_dense_concat` | `dev_dense_qr` | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | `dev_fuse_bm25_concat_dense_qr_a0.5_k10` |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `politics_ex_90729_neg_2` (71.1358) | `politics_ex_93394_neg_30` (26.3710) | `politics_ex_89752_google_neg_6` (35.6784) | `politics_ex_90729_neg_73` (0.5159) | `politics_ex_90729_doc_6` (0.3917) **[GOLD]** | `politics_ex_90729_doc_6` (0.0736) **[GOLD]** | `politics_ex_90729_doc_6` (0.0693) **[GOLD]** |
| 2 | `politics_ex_93394_neg_12` (56.8206) | `politics_ex_93394_google_neg_214` (26.1585) | `politics_ex_89752_google_neg_376` (30.3757) | `politics_ex_90729_doc_5` (0.5130) | `politics_ex_90729_doc_5` (0.3791) | `politics_ex_90729_neg_6` (0.0557) | `politics_ex_90729_neg_6` (0.0540) |
| 3 | `politics_ex_90729_neg_8` (55.5267) | `politics_ex_91207_neg_16` (24.5691) | `politics_ex_90729_neg_75` (27.7225) | `politics_ex_90729_doc_6` (0.5126) **[GOLD]** | `politics_ex_90729_doc_0` (0.3660) | `politics_ex_90729_doc_5` (0.0542) | `politics_ex_90729_neg_2` (0.0518) |
| 4 | `politics_ex_90729_neg_55` (54.3013) | `politics_ex_91144_doc_3` (23.6307) | `politics_ex_90729_neg_6` (26.2619) | `politics_ex_90729_neg_72` (0.5089) | `politics_ex_90729_neg_73` (0.3657) | `politics_ex_90729_doc_0` (0.0488) | `politics_ex_90729_neg_55` (0.0509) |
| 5 | `politics_ex_90729_neg_0` (53.7251) | `politics_ex_91493_google_neg_0` (23.2365) | `politics_ex_88698_google_neg_55` (25.6609) | `politics_ex_90729_neg_23` (0.5069) | `politics_ex_90729_doc_4` (0.3607) | `politics_ex_90729_neg_55` (0.0468) | `politics_ex_90729_doc_5` (0.0469) |

#### Case 2: `psychology` / `0_turn_2` (T2, delta=+0.7977)
- **Original Query (`T2`):** Are there certain mental habits that make us more likely to change our minds for no real reason?
- **Conversation History:** Q: In belief formation, can our confidence in something shift even if we don't get new information? A: Yes, our confidence in a belief can shift even without new information. This happens because of confirmation bias, where we focus on or remember informati...
- **Query (`concat`):** Are there certain mental habits that make us more likely to change our minds for no real reason? Conversation History: Q: In belief formation, can our confidence in something shift even if we don't get new information? A: Yes, our confidence in a belief can...
- **Query (`qr`):** What cognitive biases or mental habits, such as confirmation bias, lead to shifts in belief confidence or changes in opinion in the absence of new information?
- **nDCG@10:** `dev_bm25_concat`: 0.0000 | `dev_bm25_raw`: 0.0000 | `dev_bm25_qr`: 0.2641 | `dev_dense_concat`: 0.4416 | `dev_dense_qr`: 0.6240 | `dev_fuse_bm25_concat_dense_qr_a0.4_k10`: 0.8503 | `dev_fuse_bm25_concat_dense_qr_a0.5_k10`: 0.7977
- **Gold Docs:** `confirmation_bias/cphpg861448p6298338_7.txt`, `confirmation_bias/cphpg861448p6298338_8.txt`

| Rank | `dev_bm25_concat` | `dev_bm25_raw` | `dev_bm25_qr` | `dev_dense_concat` | `dev_dense_qr` | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | `dev_fuse_bm25_concat_dense_qr_a0.5_k10` |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `excessive_shock/7warningsignsacutestressreactionemotionalshockhtm_479.txt` (70.1241) | `habit_addiction/habitvsaddiction_13.txt` (31.1149) | `emotion_definition/whatiscognition2794982_16.txt` (43.4165) | `russell/whyisitsohardtochangepeoplesminds_52.txt` (0.6074) | `trust_expert/S0022053121002180_10.txt` (0.5418) | `confirmation_bias/cphpg861448p6298338_8.txt` (0.0654) **[GOLD]** | `confirmation_bias/cphpg861448p6298338_8.txt` (0.0609) **[GOLD]** |
| 2 | `masochism/masochismandthepleasureofpain_20.txt` (68.6504) | `mentalblock/howtofindclaritywhenyoureconfusedaboutwhattodo_63.txt` (29.1358) | `change_belief/Listofcognitivebiases_66.txt` (38.9845) | `russell/whyisitsohardtochangepeoplesminds_56.txt` (0.5706) | `confirmation_bias/cphpg861448p6298338_8.txt` (0.5371) **[GOLD]** | `trust_expert/S0022053121002180_10.txt` (0.0553) | `trust_expert/S0022053121002180_10.txt` (0.0464) |
| 3 | `masochism/masochismandthepleasureofpain_19.txt` (68.3097) | `rumination/IhaveaproblemthatinsidemymindIimaginemyselfarguingthetypebeforeafightwithsomeoneandfinallyIbecomeangryinreallifeIsthatnormal_50.txt` (27.9976) | `mentalblock/Mentalblock_6.txt` (38.7919) | `change_belief/Listofcognitivebiases_64.txt` (0.5690) | `change_belief/Listofcognitivebiases_64.txt` (0.5290) | `change_belief/Listofcognitivebiases_64.txt` (0.0462) | `excessive_shock/7warningsignsacutestressreactionemotionalshockhtm_479.txt` (0.0455) |
| 4 | `materialism/Ismindreadingscientificallypossible_9.txt` (67.5796) | `habit_addiction/differencebetweenbadhabitsaddictionwendywood_33.txt` (26.5008) | `confirmation_bias/cphpg861448p6298338_8.txt` (37.9066) **[GOLD]** | `trust_expert/S0022053121002180_10.txt` (0.5641) | `trust_expert/S0022053121002180_28.txt` (0.5248) | `trust_expert/S0022053121002180_28.txt` (0.0434) | `masochism/masochismandthepleasureofpain_20.txt` (0.0417) |
| 5 | `masochism/masochismandthepleasureofpain_18.txt` (66.3465) | `mentalblock/Mentalblock_6.txt` (26.1638) | `change_belief/Listofcognitivebiases_44.txt` (36.8610) | `confirmation_bias/cphpg861448p6298338_8.txt` (0.5612) **[GOLD]** | `confirmation_bias/cphpg861448p6298338_7.txt` (0.5238) **[GOLD]** | `confirmation_bias/cphpg861448p6298338_7.txt` (0.0413) **[GOLD]** | `change_belief/Listofcognitivebiases_64.txt` (0.0385) |

#### Case 3: `robotics` / `82_turn_2` (T2, delta=+0.7109)
- **Original Query (`T2`):** Is that kind of setup how DWAPlannerROS manages its own dynamic parameters for different planners or costmaps?
- **Conversation History:** Q: In ROS, is it possible to use multiple dynamic reconfigure servers for different sensor namespaces in one node? A: Yes, you can set up multiple dynamic reconfigure servers for different sensor namespaces in one node. The key is to use a separate NodeHand...
- **Query (`concat`):** Is that kind of setup how DWAPlannerROS manages its own dynamic parameters for different planners or costmaps? Conversation History: Q: In ROS, is it possible to use multiple dynamic reconfigure servers for different sensor namespaces in one node? A: Yes, y...
- **Query (`qr`):** Does DWAPlannerROS use multiple dynamic reconfigure servers with separate NodeHandles to manage dynamic parameters for different planners or costmaps in ROS?
- **nDCG@10:** `dev_bm25_concat`: 0.2891 | `dev_bm25_raw`: 0.6309 | `dev_bm25_qr`: 1.0000 | `dev_dense_concat`: 0.0000 | `dev_dense_qr`: 0.6309 | `dev_fuse_bm25_concat_dense_qr_a0.4_k10`: 1.0000 | `dev_fuse_bm25_concat_dense_qr_a0.5_k10`: 1.0000
- **Gold Docs:** `dynamic_reconfig/dwaplannerroscpp_2.txt`

| Rank | `dev_bm25_concat` | `dev_bm25_raw` | `dev_bm25_qr` | `dev_dense_concat` | `dev_dense_qr` | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | `dev_fuse_bm25_concat_dense_qr_a0.5_k10` |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `planner_selector/2086_174.txt` (78.9713) | `dynamic_reconfig/dwaplannerroscpp_3.txt` (56.4601) | `dynamic_reconfig/dwaplannerroscpp_2.txt` (67.5874) **[GOLD]** | `costmap_subscript/indexhtml_50.txt` (0.6450) | `dynamic_reconfig/dwaplannerroscpp_1.txt` (0.4984) | `dynamic_reconfig/dwaplannerroscpp_2.txt` (0.0700) **[GOLD]** | `dynamic_reconfig/dwaplannerroscpp_2.txt` (0.0667) **[GOLD]** |
| 2 | `planner_selector/2086_194.txt` (78.9713) | `dynamic_reconfig/dwaplannerroscpp_2.txt` (51.0027) **[GOLD]** | `dynamic_reconfig/dwaplannerroscpp_3.txt` (58.1730) | `planner_selector/2086_86.txt` (0.6153) | `dynamic_reconfig/dwaplannerroscpp_2.txt` (0.4977) **[GOLD]** | `dynamic_reconfig/dwaplannerroscpp_1.txt` (0.0683) | `dynamic_reconfig/dwaplannerroscpp_1.txt` (0.0627) |
| 3 | `ros2_dependency/roslaunchhtml_39.txt` (73.4965) | `dynamic_reconfig/dwaplannerroscpp_1.txt` (38.4173) | `ros_file_convert/changeshtml_71.txt` (56.1387) | `planner_selector/2086_119.txt` (0.6029) | `planner_selector/2086_147.txt` (0.4507) | `planner_selector/2086_147.txt` (0.0462) | `planner_selector/2086_174.txt` (0.0513) |
| 4 | `ros_file_convert/changeshtml_71.txt` (68.8566) | `ros2_dependency/roslaunchhtml_39.txt` (36.5580) | `dynamic_reconfig/dwaplannerroscpp_1.txt` (49.5689) | `ros_yaml/rclpyparamstutorialg_109.txt` (0.5928) | `costmap_subscript/indexhtml_50.txt` (0.4394) | `costmap_subscript/indexhtml_50.txt` (0.0437) | `planner_selector/2086_194.txt` (0.0448) |
| 5 | `ros2_dependency/roslaunchhtml_38.txt` (68.1480) | `nv_planner/configuringsmacplann_11.txt` (35.9066) | `ros2_dependency/roslaunchhtml_38.txt` (44.1916) | `planner_selector/2086_144.txt` (0.5927) | `planner_selector/2086_71.txt` (0.4333) | `planner_selector/2086_174.txt` (0.0434) | `ros_file_convert/changeshtml_71.txt` (0.0439) |
