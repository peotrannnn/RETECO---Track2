# RETECO Track 2 — Analysis Report (`train`)

## Bảng 1 — So sánh tổng hợp các cấu hình

| Run ID | Split | Query Mode | Domains | Topics | nDCG@10 | MAP@10 | Recall@10 | MRR | P@10 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_bm25_raw` | train | - | 3 | 464 | 0.1340 | 0.0884 | 0.2137 | 0.1457 | 0.0461 |
| `train_bm25_concat` | train | - | 3 | 464 | 0.3492 | 0.2610 | 0.4793 | 0.3872 | 0.1021 |

## Bảng 2 — Phân rã chi tiết

### Bảng 2a — Phân rã nDCG@10 theo Domain

| Domain | `train_bm25_raw` | `train_bm25_concat` |
| :--- | ---: | ---: |
| `drones` | 0.1400 | 0.3162 |
| `law` | 0.1047 | 0.2721 |
| `economics` | 0.1573 | 0.4593 |
| **Macro-Average** | **0.1340** | **0.3492** |

### Bảng 2b — Phân rã nDCG@10 theo Độ sâu Lượt thoại (T1..T5+)

| Turn Depth | `train_bm25_raw` | `train_bm25_concat` |
| :--- | ---: | ---: |
| **T1** | 0.1980 | 0.1980 |
| **T2** | 0.1233 | 0.3685 |
| **T3** | 0.1173 | 0.4199 |
| **T4** | 0.0845 | 0.4118 |
| **T5+** | 0.1171 | 0.4124 |

## Phân tích lỗi & Running Example

### Best Cases

#### Case 1: `economics` / `101_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** I’m curious—has globalization actually made it easier for developed countries to switch to renewables?
- **Conversation History:** Q: In international tourism, has globalization helped developed countries lower carbon emissions, and what does that mean for the environment? A: Globalization actually helps developed countries reduce carbon emissions from international tourism over time....
- **Query (`concat`):** I’m curious—has globalization actually made it easier for developed countries to switch to renewables? Conversation History: Q: In international tourism, has globalization helped developed countries lower carbon emissions, and what does that mean for the en...
- **nDCG@10:** `train_bm25_raw`: 0.0000 | `train_bm25_concat`: 1.0000
- **Gold Docs:** `globalization_developing/s11356019073724_20.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `water_economic_nature/1627_1.txt` (34.7076) | `globalization_developing/s11356019073724_20.txt` (116.1146) **[GOLD]** |
| 2 | `globalization_developing/impactglobalizationd_38.txt` (33.8305) | `volunteerdillema/Tragedyofthecommons_255.txt` (87.7119) |
| 3 | `globalization_developing/globalizationproduct_19.txt` (32.1789) | `globalization_developing/s11356019073724_323.txt` (72.0870) |
| 4 | `domestic_foreign/foreigndebtasp_8.txt` (31.3941) | `globalization_developing/s11356019073724_177.txt` (69.5922) |
| 5 | `stole/articleA007enxml_5.txt` (28.7719) | `globalization_developing/s11356019073724_202.txt` (66.2845) |

#### Case 2: `economics` / `27_turn_6` (T5+, delta=+1.0000)
- **Original Query (`T6`):** Why pick $60 specifically—does that number really make a difference for Russia or the rest of the market?
- **Conversation History:** Q: In the Russian oil price cap, how much could this actually cut Russia's oil revenue compared to before? A: The oil price cap is expected to reduce Russia’s oil revenue, but experts aren’t sure exactly by how much. Most agree it will have some impact, esp...
- **Query (`concat`):** Why pick $60 specifically—does that number really make a difference for Russia or the rest of the market? Conversation History: Q: In the Russian oil price cap, how much could this actually cut Russia's oil revenue compared to before? A: The oil price cap i...
- **nDCG@10:** `train_bm25_raw`: 0.0000 | `train_bm25_concat`: 1.0000
- **Gold Docs:** `oil_price_cap/businessreview20220928willanoilpricecapmanagetoreducethepdf_0.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `sabotage_product/4727825_120.txt` (26.6926) | `oil_price_cap/businessreview20220928willanoilpricecapmanagetoreducethepdf_0.txt` (197.2258) **[GOLD]** |
| 2 | `blotto/itemid31283026_883.txt` (26.5802) | `oil_price_cap/businessreview20220928willanoilpricecapmanagetoreducethepdf_1.txt` (171.0290) |
| 3 | `blotto/itemid31283026_327.txt` (24.3046) | `oil_price_cap/businessreview20220928willanoilpricecapmanagetoreducethepdf_2.txt` (149.0276) |
| 4 | `russia_sanction_oil/ussanctionsrussiacentralbankhtml_0.txt` (23.8578) | `ruble_sanction/sanctionsandrussiaswarlimitingputinscapabilities_328.txt` (141.6060) |
| 5 | `diminish_return/Giventhelawofdiminishingreturnsandopportunitycostsdoesiteconomicallymakesensetoeradicateadisease_26.txt` (23.7144) | `russia_sanction_oil/2023Russianoilproductssanctionsandpricecap_97.txt` (127.0547) |

### Worst Cases

#### Case 1: `economics` / `55_turn_2` (T2, delta=-0.6438)
- **Original Query (`T2`):** I wonder why they hesitated to use those controls against Japan back in 1937—was something holding them back?
- **Conversation History:** Q: In WWII finance, how did freezing Danish and Norwegian assets show what was possible with asset freezes? A: Freezing Danish and Norwegian assets during WWII really showed how powerful asset freezes could be. By quickly blocking all financial transactions...
- **Query (`concat`):** I wonder why they hesitated to use those controls against Japan back in 1937—was something holding them back? Conversation History: Q: In WWII finance, how did freezing Danish and Norwegian assets show what was possible with asset freezes? A: Freezing Danis...
- **nDCG@10:** `train_bm25_raw`: 1.0000 | `train_bm25_concat`: 0.3562
- **Gold Docs:** `freeze_gemany_japan/StaffChapter3html_12.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `freeze_gemany_japan/StaffChapter3html_12.txt` (36.5240) **[GOLD]** | `freeze_gemany_japan/StaffChapter3html_9.txt` (117.7695) |
| 2 | `freeze_gemany_japan/axispowersinworldwarii_62.txt` (32.3645) | `freeze_gemany_japan/StaffChapter3html_59.txt` (78.5974) |
| 3 | `fed/1739867_15.txt` (29.5100) | `russia_sanction_oil/ussanctionsrussiacentralbankhtml_0.txt` (75.0660) |
| 4 | `efficiency_equity/495_220.txt` (29.3286) | `freeze_gemany_japan/StaffChapter3html_60.txt` (69.7249) |
| 5 | `cpi_shift/articleA001enxml_160.txt` (29.2750) | `freeze_gemany_japan/StaffChapter3html_16.txt` (58.9389) |

#### Case 2: `economics` / `55_turn_4` (T4, delta=-0.6438)
- **Original Query (`T4`):** Was it the State Department’s worries about staying neutral that kept them from freezing those central bank assets?
- **Conversation History:** Q: In WWII finance, how did freezing Danish and Norwegian assets show what was possible with asset freezes? A: Freezing Danish and Norwegian assets during WWII really showed how powerful asset freezes could be. By quickly blocking all financial transactions...
- **Query (`concat`):** Was it the State Department’s worries about staying neutral that kept them from freezing those central bank assets? Conversation History: Q: In WWII finance, how did freezing Danish and Norwegian assets show what was possible with asset freezes? A: Freezing...
- **nDCG@10:** `train_bm25_raw`: 1.0000 | `train_bm25_concat`: 0.3562
- **Gold Docs:** `freeze_gemany_japan/StaffChapter3html_15.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `freeze_gemany_japan/StaffChapter3html_15.txt` (48.6339) **[GOLD]** | `russia_sanction_oil/ussanctionsrussiacentralbankhtml_0.txt` (118.5397) |
| 2 | `russia_sanction_oil/ussanctionsrussiacentralbankhtml_0.txt` (44.8785) | `freeze_gemany_japan/StaffChapter3html_9.txt` (118.4285) |
| 3 | `freeze_gemany_japan/StaffChapter3html_16.txt` (44.2165) | `freeze_gemany_japan/StaffChapter3html_16.txt` (97.9564) |
| 4 | `freeze_gemany_japan/StaffChapter3html_60.txt` (42.8967) | `freeze_gemany_japan/StaffChapter3html_59.txt` (95.4748) |
| 5 | `freeze_gemany_japan/StaffChapter3html_344.txt` (34.2599) | `freeze_gemany_japan/StaffChapter3html_12.txt` (91.6806) |

### Running Example Candidates (turn_id >= 2)

#### Case 1: `economics` / `101_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** I’m curious—has globalization actually made it easier for developed countries to switch to renewables?
- **Conversation History:** Q: In international tourism, has globalization helped developed countries lower carbon emissions, and what does that mean for the environment? A: Globalization actually helps developed countries reduce carbon emissions from international tourism over time....
- **Query (`concat`):** I’m curious—has globalization actually made it easier for developed countries to switch to renewables? Conversation History: Q: In international tourism, has globalization helped developed countries lower carbon emissions, and what does that mean for the en...
- **nDCG@10:** `train_bm25_raw`: 0.0000 | `train_bm25_concat`: 1.0000
- **Gold Docs:** `globalization_developing/s11356019073724_20.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `water_economic_nature/1627_1.txt` (34.7076) | `globalization_developing/s11356019073724_20.txt` (116.1146) **[GOLD]** |
| 2 | `globalization_developing/impactglobalizationd_38.txt` (33.8305) | `volunteerdillema/Tragedyofthecommons_255.txt` (87.7119) |
| 3 | `globalization_developing/globalizationproduct_19.txt` (32.1789) | `globalization_developing/s11356019073724_323.txt` (72.0870) |
| 4 | `domestic_foreign/foreigndebtasp_8.txt` (31.3941) | `globalization_developing/s11356019073724_177.txt` (69.5922) |
| 5 | `stole/articleA007enxml_5.txt` (28.7719) | `globalization_developing/s11356019073724_202.txt` (66.2845) |

#### Case 2: `economics` / `27_turn_6` (T5+, delta=+1.0000)
- **Original Query (`T6`):** Why pick $60 specifically—does that number really make a difference for Russia or the rest of the market?
- **Conversation History:** Q: In the Russian oil price cap, how much could this actually cut Russia's oil revenue compared to before? A: The oil price cap is expected to reduce Russia’s oil revenue, but experts aren’t sure exactly by how much. Most agree it will have some impact, esp...
- **Query (`concat`):** Why pick $60 specifically—does that number really make a difference for Russia or the rest of the market? Conversation History: Q: In the Russian oil price cap, how much could this actually cut Russia's oil revenue compared to before? A: The oil price cap i...
- **nDCG@10:** `train_bm25_raw`: 0.0000 | `train_bm25_concat`: 1.0000
- **Gold Docs:** `oil_price_cap/businessreview20220928willanoilpricecapmanagetoreducethepdf_0.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `sabotage_product/4727825_120.txt` (26.6926) | `oil_price_cap/businessreview20220928willanoilpricecapmanagetoreducethepdf_0.txt` (197.2258) **[GOLD]** |
| 2 | `blotto/itemid31283026_883.txt` (26.5802) | `oil_price_cap/businessreview20220928willanoilpricecapmanagetoreducethepdf_1.txt` (171.0290) |
| 3 | `blotto/itemid31283026_327.txt` (24.3046) | `oil_price_cap/businessreview20220928willanoilpricecapmanagetoreducethepdf_2.txt` (149.0276) |
| 4 | `russia_sanction_oil/ussanctionsrussiacentralbankhtml_0.txt` (23.8578) | `ruble_sanction/sanctionsandrussiaswarlimitingputinscapabilities_328.txt` (141.6060) |
| 5 | `diminish_return/Giventhelawofdiminishingreturnsandopportunitycostsdoesiteconomicallymakesensetoeradicateadisease_26.txt` (23.7144) | `russia_sanction_oil/2023Russianoilproductssanctionsandpricecap_97.txt` (127.0547) |

#### Case 3: `economics` / `29_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** But if their equity goes negative, why isn’t that seen as a big risk for the whole financial system?
- **Conversation History:** Q: In central banking, how can a central bank still function well even if its equity goes negative? A: A central bank can still function well even if its equity goes negative because, unlike regular banks, it doesn’t operate to make profits or face the same...
- **Query (`concat`):** But if their equity goes negative, why isn’t that seen as a big risk for the whole financial system? Conversation History: Q: In central banking, how can a central bank still function well even if its equity goes negative? A: A central bank can still functi...
- **nDCG@10:** `train_bm25_raw`: 0.0000 | `train_bm25_concat`: 1.0000
- **Gold Docs:** `negative_commercial/bispap71pdf_2.txt`

| Rank | `train_bm25_raw` | `train_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `efficiency_equity/equityefficiencytrad1_13.txt` (30.0671) | `negative_commercial/bispap71pdf_2.txt` (96.1645) **[GOLD]** |
| 2 | `deregulation/48614398pdf_19.txt` (28.8400) | `negative_commercial/ko230930apdf_11.txt` (82.0347) |
| 3 | `merger_paradox/eppasp_8.txt` (26.9989) | `negative_commercial/ko230930apdf_12.txt` (76.4945) |
| 4 | `basel3/leverageratios_114.txt` (26.8790) | `negative_commercial/ko230930apdf_9.txt` (71.0117) |
| 5 | `globalization_developing/impactglobalizationd_33.txt` (25.7921) | `negative_commercial/ko230930apdf_10.txt` (70.9104) |
