# RETECO Track 2 — Analysis Report (`train`)

## Bảng 1 — So sánh tổng hợp các cấu hình

| Run ID | Split | Query Mode | Domains | Topics | nDCG@10 | MAP@10 | Recall@10 | MRR | P@10 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_bm25_raw` | train | - | 3 | 464 | 0.1340 | 0.0884 | 0.2137 | 0.1457 | 0.0461 |
| `train_bm25_qr` | train | qr | 3 | 464 | 0.3033 | 0.2243 | 0.4249 | 0.3389 | 0.0909 |
| `train_bm25_concat` | train | - | 3 | 464 | 0.3492 | 0.2610 | 0.4793 | 0.3872 | 0.1021 |

## Bảng 2 — Phân rã chi tiết

### Bảng 2a — Phân rã nDCG@10 theo Domain

| Domain | `train_bm25_raw` | `train_bm25_qr` | `train_bm25_concat` |
| :--- | ---: | ---: | ---: |
| `drones` | 0.1400 | 0.2329 | 0.3162 |
| `law` | 0.1047 | 0.2397 | 0.2721 |
| `economics` | 0.1573 | 0.4374 | 0.4593 |
| **Macro-Average** | **0.1340** | **0.3033** | **0.3492** |

### Bảng 2b — Phân rã nDCG@10 theo Độ sâu Lượt thoại (T1..T5+)

| Turn Depth | `train_bm25_raw` | `train_bm25_qr` | `train_bm25_concat` |
| :--- | ---: | ---: | ---: |
| **T1** | 0.1980 | 0.2409 | 0.1980 |
| **T2** | 0.1233 | 0.3088 | 0.3685 |
| **T3** | 0.1173 | 0.3487 | 0.4199 |
| **T4** | 0.0845 | 0.3343 | 0.4118 |
| **T5+** | 0.1171 | 0.2817 | 0.4124 |

## Phân tích lỗi & Running Example

### Best Cases

#### Case 1: `economics` / `101_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** I’m curious—has globalization actually made it easier for developed countries to switch to renewables?
- **Conversation History:** Q: In international tourism, has globalization helped developed countries lower carbon emissions, and what does that mean for the environment? A: Globalization actually helps developed countries reduce carbon emissions from international tourism over time....
- **Query (`concat`):** I’m curious—has globalization actually made it easier for developed countries to switch to renewables? Conversation History: Q: In international tourism, has globalization helped developed countries lower carbon emissions, and what does that mean for the en...
- **Query (`qr`):** Has globalization facilitated the transition to renewable energy sources for developed countries, particularly in the context of reducing carbon emissions from international tourism?
- **nDCG@10:** `train_bm25_raw`: 0.0000 | `train_bm25_concat`: 1.0000 | `train_bm25_qr`: 1.0000
- **Gold Docs:** `globalization_developing/s11356019073724_20.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `water_economic_nature/1627_1.txt` (34.7076) | `globalization_developing/s11356019073724_20.txt` (116.1146) **[GOLD]** | `globalization_developing/s11356019073724_20.txt` (111.5395) **[GOLD]** |
| 2 | `globalization_developing/impactglobalizationd_38.txt` (33.8305) | `volunteerdillema/Tragedyofthecommons_255.txt` (87.7119) | `globalization_developing/s11356019073724_177.txt` (62.9992) |
| 3 | `globalization_developing/globalizationproduct_19.txt` (32.1789) | `globalization_developing/s11356019073724_323.txt` (72.0870) | `volunteerdillema/Tragedyofthecommons_255.txt` (58.1055) |
| 4 | `domestic_foreign/foreigndebtasp_8.txt` (31.3941) | `globalization_developing/s11356019073724_177.txt` (69.5922) | `impression_management/drivingcompanyvaluew_52.txt` (58.0463) |
| 5 | `stole/articleA007enxml_5.txt` (28.7719) | `globalization_developing/s11356019073724_202.txt` (66.2845) | `globalization_developing/s11356019073724_323.txt` (57.8060) |

#### Case 2: `economics` / `29_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** But if their equity goes negative, why isn’t that seen as a big risk for the whole financial system?
- **Conversation History:** Q: In central banking, how can a central bank still function well even if its equity goes negative? A: A central bank can still function well even if its equity goes negative because, unlike regular banks, it doesn’t operate to make profits or face the same...
- **Query (`concat`):** But if their equity goes negative, why isn’t that seen as a big risk for the whole financial system? Conversation History: Q: In central banking, how can a central bank still function well even if its equity goes negative? A: A central bank can still functi...
- **Query (`qr`):** Why is negative equity in a central bank not considered a systemic risk to the overall financial system?
- **nDCG@10:** `train_bm25_raw`: 0.0000 | `train_bm25_concat`: 1.0000 | `train_bm25_qr`: 1.0000
- **Gold Docs:** `negative_commercial/bispap71pdf_2.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `efficiency_equity/equityefficiencytrad1_13.txt` (30.0671) | `negative_commercial/bispap71pdf_2.txt` (96.1645) **[GOLD]** | `negative_commercial/bispap71pdf_2.txt` (34.4910) **[GOLD]** |
| 2 | `deregulation/48614398pdf_19.txt` (28.8400) | `negative_commercial/ko230930apdf_11.txt` (82.0347) | `negative_commercial/ko230930apdf_9.txt` (32.4548) |
| 3 | `merger_paradox/eppasp_8.txt` (26.9989) | `negative_commercial/ko230930apdf_12.txt` (76.4945) | `negative_commercial/ko230930apdf_12.txt` (32.1884) |
| 4 | `basel3/leverageratios_114.txt` (26.8790) | `negative_commercial/ko230930apdf_9.txt` (71.0117) | `negative_commercial/ko230930apdf_10.txt` (30.5328) |
| 5 | `globalization_developing/impactglobalizationd_33.txt` (25.7921) | `negative_commercial/ko230930apdf_10.txt` (70.9104) | `invest_risk_return/riskandreturn_46.txt` (30.3243) |

### Worst Cases

#### Case 1: `law` / `ex_110704_turn_4` (T4, delta=-0.6309)
- **Original Query (`T4`):** Is it possible for Mr Frisby to actually get those shares back, since his money was used to buy them?
- **Conversation History:** Q: In legal mistakes, what happens if a lawyer pays the wrong person because they misidentify someone, even after being told otherwise? A: If a lawyer pays the wrong person because they misidentify someone, even after being told otherwise, it could be seen...
- **Query (`concat`):** Is it possible for Mr Frisby to actually get those shares back, since his money was used to buy them? Conversation History: Q: In legal mistakes, what happens if a lawyer pays the wrong person because they misidentify someone, even after being told otherwis...
- **Query (`qr`):** Can Mr Frisby recover shares purchased with the £2,000 paid by mistake to Lord Biskerton under the principles of restitution and unjust enrichment?
- **nDCG@10:** `train_bm25_raw`: 0.6309 | `train_bm25_concat`: 0.0000 | `train_bm25_qr`: 0.0000
- **Gold Docs:** `law_ex_110704_doc_3`

| Rank | `train_bm25_raw` | `train_bm25_concat` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `law_ex_110704_neg_21` (29.8470) | `law_ex_110704_doc_2` (158.2294) | `law_ex_110704_doc_2` (83.3780) |
| 2 | `law_ex_110704_doc_3` (29.5313) **[GOLD]** | `law_ex_110704_neg_18` (153.7713) | `law_ex_110704_neg_17` (79.3534) |
| 3 | `law_ex_111150_google_neg_54` (25.2138) | `law_ex_110704_neg_17` (127.0503) | `law_ex_110704_neg_18` (70.9731) |
| 4 | `law_ex_110704_neg_23` (23.3143) | `law_ex_111040_google_neg_230` (91.5370) | `law_ex_110323_google_neg_415` (44.7245) |
| 5 | `law_ex_106352_google_neg_127` (22.9313) | `law_ex_110334_google_neg_204` (87.7966) | `law_ex_111040_google_neg_434` (41.6123) |

#### Case 2: `economics` / `29_turn_1` (T1, delta=-0.6131)
- **Original Query (`T1`):** In central banking, how can a central bank still function well even if its equity goes negative?
- **Query (`concat`):** In central banking, how can a central bank still function well even if its equity goes negative?
- **Query (`qr`):** How can a central bank maintain operational effectiveness and conduct monetary policy when it has negative equity or negative capital?
- **nDCG@10:** `train_bm25_raw`: 0.6131 | `train_bm25_concat`: 0.6131 | `train_bm25_qr`: 0.0000
- **Gold Docs:** `negative_commercial/bispap71pdf_2.txt`, `negative_commercial/bispap71pdf_3.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `negative_commercial/bispap71pdf_2.txt` (41.4817) **[GOLD]** | `negative_commercial/bispap71pdf_2.txt` (41.4817) **[GOLD]** | `negative_commercial/ko230930apdf_11.txt` (61.9116) |
| 2 | `negative_commercial/ko230930apdf_12.txt` (37.3869) | `negative_commercial/ko230930apdf_12.txt` (37.3869) | `negative_commercial/ko230930apdf_12.txt` (54.5084) |
| 3 | `negative_commercial/ko230930apdf_11.txt` (34.1121) | `negative_commercial/ko230930apdf_11.txt` (34.1121) | `negative_commercial/ko230930apdf_10.txt` (54.4281) |
| 4 | `negative_commercial/ko230930apdf_10.txt` (34.0321) | `negative_commercial/ko230930apdf_10.txt` (34.0321) | `negative_commercial/ko230930apdf_9.txt` (50.2679) |
| 5 | `russia_rich/Resourcecurse_70.txt` (32.3437) | `russia_rich/Resourcecurse_70.txt` (32.3437) | `negative_commercial/ko230930apdf_6.txt` (49.7712) |

### Running Example Candidates (turn_id >= 2)

#### Case 1: `economics` / `101_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** I’m curious—has globalization actually made it easier for developed countries to switch to renewables?
- **Conversation History:** Q: In international tourism, has globalization helped developed countries lower carbon emissions, and what does that mean for the environment? A: Globalization actually helps developed countries reduce carbon emissions from international tourism over time....
- **Query (`concat`):** I’m curious—has globalization actually made it easier for developed countries to switch to renewables? Conversation History: Q: In international tourism, has globalization helped developed countries lower carbon emissions, and what does that mean for the en...
- **Query (`qr`):** Has globalization facilitated the transition to renewable energy sources for developed countries, particularly in the context of reducing carbon emissions from international tourism?
- **nDCG@10:** `train_bm25_raw`: 0.0000 | `train_bm25_concat`: 1.0000 | `train_bm25_qr`: 1.0000
- **Gold Docs:** `globalization_developing/s11356019073724_20.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `water_economic_nature/1627_1.txt` (34.7076) | `globalization_developing/s11356019073724_20.txt` (116.1146) **[GOLD]** | `globalization_developing/s11356019073724_20.txt` (111.5395) **[GOLD]** |
| 2 | `globalization_developing/impactglobalizationd_38.txt` (33.8305) | `volunteerdillema/Tragedyofthecommons_255.txt` (87.7119) | `globalization_developing/s11356019073724_177.txt` (62.9992) |
| 3 | `globalization_developing/globalizationproduct_19.txt` (32.1789) | `globalization_developing/s11356019073724_323.txt` (72.0870) | `volunteerdillema/Tragedyofthecommons_255.txt` (58.1055) |
| 4 | `domestic_foreign/foreigndebtasp_8.txt` (31.3941) | `globalization_developing/s11356019073724_177.txt` (69.5922) | `impression_management/drivingcompanyvaluew_52.txt` (58.0463) |
| 5 | `stole/articleA007enxml_5.txt` (28.7719) | `globalization_developing/s11356019073724_202.txt` (66.2845) | `globalization_developing/s11356019073724_323.txt` (57.8060) |

#### Case 2: `economics` / `29_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** But if their equity goes negative, why isn’t that seen as a big risk for the whole financial system?
- **Conversation History:** Q: In central banking, how can a central bank still function well even if its equity goes negative? A: A central bank can still function well even if its equity goes negative because, unlike regular banks, it doesn’t operate to make profits or face the same...
- **Query (`concat`):** But if their equity goes negative, why isn’t that seen as a big risk for the whole financial system? Conversation History: Q: In central banking, how can a central bank still function well even if its equity goes negative? A: A central bank can still functi...
- **Query (`qr`):** Why is negative equity in a central bank not considered a systemic risk to the overall financial system?
- **nDCG@10:** `train_bm25_raw`: 0.0000 | `train_bm25_concat`: 1.0000 | `train_bm25_qr`: 1.0000
- **Gold Docs:** `negative_commercial/bispap71pdf_2.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `efficiency_equity/equityefficiencytrad1_13.txt` (30.0671) | `negative_commercial/bispap71pdf_2.txt` (96.1645) **[GOLD]** | `negative_commercial/bispap71pdf_2.txt` (34.4910) **[GOLD]** |
| 2 | `deregulation/48614398pdf_19.txt` (28.8400) | `negative_commercial/ko230930apdf_11.txt` (82.0347) | `negative_commercial/ko230930apdf_9.txt` (32.4548) |
| 3 | `merger_paradox/eppasp_8.txt` (26.9989) | `negative_commercial/ko230930apdf_12.txt` (76.4945) | `negative_commercial/ko230930apdf_12.txt` (32.1884) |
| 4 | `basel3/leverageratios_114.txt` (26.8790) | `negative_commercial/ko230930apdf_9.txt` (71.0117) | `negative_commercial/ko230930apdf_10.txt` (30.5328) |
| 5 | `globalization_developing/impactglobalizationd_33.txt` (25.7921) | `negative_commercial/ko230930apdf_10.txt` (70.9104) | `invest_risk_return/riskandreturn_46.txt` (30.3243) |

#### Case 3: `economics` / `34_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** Does the fact that banks can’t sell or use their Fed stock really challenge the idea that the Fed’s private?
- **Conversation History:** Q: Regarding the Federal Reserve, how is its ownership structure different from a regular private company? A: The Federal Reserve is set up a bit differently from a regular private company. While its Board of Governors acts as an independent government agen...
- **Query (`concat`):** Does the fact that banks can’t sell or use their Fed stock really challenge the idea that the Fed’s private? Conversation History: Q: Regarding the Federal Reserve, how is its ownership structure different from a regular private company? A: The Federal Rese...
- **Query (`qr`):** Does the restriction preventing member banks from selling or using their Federal Reserve stock as collateral challenge the characterization of the Federal Reserve's private ownership structure?
- **nDCG@10:** `train_bm25_raw`: 0.0000 | `train_bm25_concat`: 1.0000 | `train_bm25_qr`: 1.0000
- **Gold Docs:** `fed/whoownsthefederalreservebanks_181.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` | `train_bm25_qr` |
| ---: | :--- | :--- | :--- |
| 1 | `Irreversibility/valuecreation_33.txt` (43.1122) | `fed/whoownsthefederalreservebanks_181.txt` (128.0877) **[GOLD]** | `fed/whoownsthefederalreservebanks_181.txt` (56.9364) **[GOLD]** |
| 2 | `matching_price/Howmuchdoesitcosttobuy100sharesofstock_38.txt` (33.5083) | `nominal_interest_rate/0111reuss1html_25.txt` (66.7730) | `onrrp/2326853pdfrefreqidfastlydefault3A1e0b8cbcb0976b37cc46b0f2f97e70ababsegmentsorigininitiatoracceptTC1_6.txt` (36.1733) |
| 3 | `purchasing_power_us_frence/whycoketastesbetterinfrance_44.txt` (31.3796) | `ceopay/ExecutiveExcess1999pdf_29.txt` (65.9200) | `omo_money_supply/bstopenmarketopshtm_86.txt` (34.7191) |
| 4 | `inflation_interest/inflationfederalreserveinterestrates_31.txt` (31.2837) | `ceopay/ExecutiveExcess1999pdf_24.txt` (62.3348) | `onrrp/2326853pdfrefreqidfastlydefault3A1e0b8cbcb0976b37cc46b0f2f97e70ababsegmentsorigininitiatoracceptTC1_5.txt` (34.1231) |
| 5 | `fed/suddenlyexpectationsforfedratecutsareallovertheplacebb093851_18.txt` (31.2768) | `impression_management/01492063221126707_9.txt` (60.7370) | `fed_reserve_balance/bstfedsbalancesheethtm_101.txt` (33.9046) |
