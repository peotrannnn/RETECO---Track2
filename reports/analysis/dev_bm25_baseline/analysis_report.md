# RETECO Track 2 — Analysis Report (`dev`)

## Bảng 1 — So sánh tổng hợp các cấu hình

| Run ID | Split | Query Mode | Domains | Topics | nDCG@10 | MAP@10 | Recall@10 | MRR | P@10 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev_bm25_raw` | dev | raw | 11 | 858 | 0.1827 | 0.1358 | 0.2794 | 0.1862 | 0.0475 |
| `dev_bm25_concat` | dev | concat | 11 | 858 | 0.4379 | 0.3613 | 0.5631 | 0.4623 | 0.1015 |

## Bảng 2 — Phân rã chi tiết

### Bảng 2a — Phân rã nDCG@10 theo Domain

| Domain | `dev_bm25_raw` | `dev_bm25_concat` |
| :--- | ---: | ---: |
| `biology` | 0.2034 | 0.6065 |
| `drones` | 0.1695 | 0.2954 |
| `earth_science` | 0.2195 | 0.6264 |
| `economics` | 0.1629 | 0.4739 |
| `hardware` | 0.1605 | 0.3378 |
| `law` | 0.1147 | 0.3437 |
| `medicalsciences` | 0.1168 | 0.1730 |
| `politics` | 0.1514 | 0.3219 |
| `psychology` | 0.2596 | 0.5726 |
| `robotics` | 0.1574 | 0.5123 |
| `sustainable_living` | 0.2938 | 0.5531 |
| **Macro-Average** | **0.1827** | **0.4379** |

### Bảng 2b — Phân rã nDCG@10 theo Độ sâu Lượt thoại (T1..T5+)

| Turn Depth | `dev_bm25_raw` | `dev_bm25_concat` |
| :--- | ---: | ---: |
| **T1** | 0.2613 | 0.2613 |
| **T2** | 0.1799 | 0.4985 |
| **T3** | 0.1572 | 0.5084 |
| **T4** | 0.1305 | 0.5039 |
| **T5+** | 0.1144 | 0.4364 |

## Phân tích lỗi & Running Example

### Best Cases

#### Case 1: `robotics` / `100_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** Is there an easy way to double-check if my package name matches everywhere it needs to?
- **Conversation History:** Q: In ROS Python nodes, how can I find the absolute path to a config file inside my package? A: You can use the RosPack class from the rospkg library in Python to find the absolute path to a package. For example, after creating a RosPack instance, you can c...
- **Query (`concat`):** Is there an easy way to double-check if my package name matches everywhere it needs to? Conversation History: Q: In ROS Python nodes, how can I find the absolute path to a config file inside my package? A: You can use the RosPack class from the rospkg libra...
- **nDCG@10:** `dev_bm25_raw`: 0.0000 | `dev_bm25_concat`: 1.0000
- **Gold Docs:** `relative_path/PackagesClientLibrar_6.txt`

| Rank | `dev_bm25_raw` | `dev_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `hardware_control/1240_15.txt` (28.7560) | `relative_path/PackagesClientLibrar_6.txt` (103.8836) **[GOLD]** |
| 2 | `dist_packages/viewtopicphpt282012_107.txt` (27.1169) | `ros2humble/880_72.txt` (53.6403) |
| 3 | `rclcpp_service_action/clienthpp1_3.txt` (25.8650) | `spawn_gui/tutorialstutrosrosla_131.txt` (53.6138) |
| 4 | `ros2humble/showthreadphpt247517_39.txt` (25.3507) | `relative_path/PackagesClientLibrar_4.txt` (53.4967) |
| 5 | `octomap_publish/todo_523.txt` (24.7291) | `relative_path/PackagesClientLibrar_2.txt` (48.8231) |

#### Case 2: `robotics` / `100_turn_3` (T3, delta=+1.0000)
- **Original Query (`T3`):** Would adding that path logic right in my node script make it work no matter where I launch from?
- **Conversation History:** Q: In ROS Python nodes, how can I find the absolute path to a config file inside my package? A: You can use the RosPack class from the rospkg library in Python to find the absolute path to a package. For example, after creating a RosPack instance, you can c...
- **Query (`concat`):** Would adding that path logic right in my node script make it work no matter where I launch from? Conversation History: Q: In ROS Python nodes, how can I find the absolute path to a config file inside my package? A: You can use the RosPack class from the ros...
- **nDCG@10:** `dev_bm25_raw`: 0.0000 | `dev_bm25_concat`: 1.0000
- **Gold Docs:** `relative_path/PackagesClientLibrar_6.txt`

| Rank | `dev_bm25_raw` | `dev_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `vscode_gazebo/29760_31.txt` (31.6683) | `relative_path/PackagesClientLibrar_6.txt` (126.9469) **[GOLD]** |
| 2 | `coordinate_frame/allp27html_128.txt` (31.4430) | `spawn_gui/tutorialstutrosrosla_131.txt` (59.1918) |
| 3 | `arduino/6498_39.txt` (31.3742) | `relative_path/PackagesClientLibrar_4.txt` (58.2978) |
| 4 | `costmap_subscript/3017_276.txt` (31.0521) | `ros2humble/UbuntuDevelopmentSet_10.txt` (56.9822) |
| 5 | `setupbash/environmenthtmlworks_9.txt` (30.5634) | `setupbash/environmenthtmlworks_9.txt` (55.4603) |

### Worst Cases

#### Case 1: `psychology` / `91_turn_4` (T4, delta=-1.0000)
- **Original Query (`T4`):** I’m curious—do those Sapap3 gene differences actually set nose-picking apart from regular OCD, biologically speaking?
- **Conversation History:** Q: In compulsive nose-picking, why isn't it officially listed as its own disorder in manuals like the DSM-5? A: Compulsive nose-picking isn't listed as its own disorder in manuals like the DSM-5, but there's a related condition called excoriation disorder,...
- **Query (`concat`):** I’m curious—do those Sapap3 gene differences actually set nose-picking apart from regular OCD, biologically speaking? Conversation History: Q: In compulsive nose-picking, why isn't it officially listed as its own disorder in manuals like the DSM-5? A: Compu...
- **nDCG@10:** `dev_bm25_raw`: 1.0000 | `dev_bm25_concat`: 0.0000
- **Gold Docs:** `picknose/Excoriationdisorder_8.txt`

| Rank | `dev_bm25_raw` | `dev_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `picknose/Excoriationdisorder_8.txt` (71.5423) **[GOLD]** | `picknose/Excoriationdisorder_11.txt` (170.9981) |
| 2 | `picknose/Excoriationdisorder_12.txt` (44.2087) | `picknose/Excoriationdisorder_12.txt` (170.7201) |
| 3 | `picknose/howharmfulisittopickyournose_42.txt` (36.2065) | `picknose/Excoriationdisorder_9.txt` (160.9251) |
| 4 | `mentalblock/confusedaboutlifejustlikeeveryoneelse_154.txt` (35.9503) | `picknose/Excoriationdisorder_4.txt` (155.3779) |
| 5 | `procedual_memory/Proceduralmemory_39.txt` (35.6996) | `picknose/Excoriationdisorder_5.txt` (131.0833) |

#### Case 2: `sustainable_living` / `103_turn_3` (T3, delta=-0.6845)
- **Original Query (`T3`):** What about those vinegar or alcohol-based deodorants—do they actually use less packaging than the usual sticks?
- **Conversation History:** Q: In deodorant use, can making your own with baking soda and cornstarch help cut down on packaging waste? A: Yes, making your own deodorant with baking soda and cornstarch can definitely help cut down on packaging waste. You can store it in a reusable cont...
- **Query (`concat`):** What about those vinegar or alcohol-based deodorants—do they actually use less packaging than the usual sticks? Conversation History: Q: In deodorant use, can making your own with baking soda and cornstarch help cut down on packaging waste? A: Yes, making y...
- **nDCG@10:** `dev_bm25_raw`: 1.0000 | `dev_bm25_concat`: 0.3155
- **Gold Docs:** `deodorant/greatbigplasticfreenontoxicdeodorantreview_9.txt`

| Rank | `dev_bm25_raw` | `dev_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `deodorant/greatbigplasticfreenontoxicdeodorantreview_9.txt` (54.3055) **[GOLD]** | `deodorant/greatbigplasticfreenontoxicdeodorantreview_5.txt` (132.1112) |
| 2 | `deodorant/underarmstickvsrollonwhowins_200.txt` (50.4199) | `deodorant/greatbigplasticfreenontoxicdeodorantreview_6.txt` (124.3929) |
| 3 | `deodorant/underarmstickvsrollonwhowins_156.txt` (43.3602) | `water_spray/live_more_sustainably_8.txt` (95.1427) |
| 4 | `deodorant/underarmstickvsrollonwhowins_167.txt` (40.7768) | `deodorant/greatbigplasticfreenontoxicdeodorantreview_7.txt` (88.8071) |
| 5 | `deodorant/underarmstickvsrollonwhowins_161.txt` (38.4074) | `deodorant/reducepackagingwaste_14.txt` (86.1817) |

### Running Example Candidates (turn_id >= 2)

#### Case 1: `robotics` / `100_turn_2` (T2, delta=+1.0000)
- **Original Query (`T2`):** Is there an easy way to double-check if my package name matches everywhere it needs to?
- **Conversation History:** Q: In ROS Python nodes, how can I find the absolute path to a config file inside my package? A: You can use the RosPack class from the rospkg library in Python to find the absolute path to a package. For example, after creating a RosPack instance, you can c...
- **Query (`concat`):** Is there an easy way to double-check if my package name matches everywhere it needs to? Conversation History: Q: In ROS Python nodes, how can I find the absolute path to a config file inside my package? A: You can use the RosPack class from the rospkg libra...
- **nDCG@10:** `dev_bm25_raw`: 0.0000 | `dev_bm25_concat`: 1.0000
- **Gold Docs:** `relative_path/PackagesClientLibrar_6.txt`

| Rank | `dev_bm25_raw` | `dev_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `hardware_control/1240_15.txt` (28.7560) | `relative_path/PackagesClientLibrar_6.txt` (103.8836) **[GOLD]** |
| 2 | `dist_packages/viewtopicphpt282012_107.txt` (27.1169) | `ros2humble/880_72.txt` (53.6403) |
| 3 | `rclcpp_service_action/clienthpp1_3.txt` (25.8650) | `spawn_gui/tutorialstutrosrosla_131.txt` (53.6138) |
| 4 | `ros2humble/showthreadphpt247517_39.txt` (25.3507) | `relative_path/PackagesClientLibrar_4.txt` (53.4967) |
| 5 | `octomap_publish/todo_523.txt` (24.7291) | `relative_path/PackagesClientLibrar_2.txt` (48.8231) |

#### Case 2: `robotics` / `100_turn_3` (T3, delta=+1.0000)
- **Original Query (`T3`):** Would adding that path logic right in my node script make it work no matter where I launch from?
- **Conversation History:** Q: In ROS Python nodes, how can I find the absolute path to a config file inside my package? A: You can use the RosPack class from the rospkg library in Python to find the absolute path to a package. For example, after creating a RosPack instance, you can c...
- **Query (`concat`):** Would adding that path logic right in my node script make it work no matter where I launch from? Conversation History: Q: In ROS Python nodes, how can I find the absolute path to a config file inside my package? A: You can use the RosPack class from the ros...
- **nDCG@10:** `dev_bm25_raw`: 0.0000 | `dev_bm25_concat`: 1.0000
- **Gold Docs:** `relative_path/PackagesClientLibrar_6.txt`

| Rank | `dev_bm25_raw` | `dev_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `vscode_gazebo/29760_31.txt` (31.6683) | `relative_path/PackagesClientLibrar_6.txt` (126.9469) **[GOLD]** |
| 2 | `coordinate_frame/allp27html_128.txt` (31.4430) | `spawn_gui/tutorialstutrosrosla_131.txt` (59.1918) |
| 3 | `arduino/6498_39.txt` (31.3742) | `relative_path/PackagesClientLibrar_4.txt` (58.2978) |
| 4 | `costmap_subscript/3017_276.txt` (31.0521) | `ros2humble/UbuntuDevelopmentSet_10.txt` (56.9822) |
| 5 | `setupbash/environmenthtmlworks_9.txt` (30.5634) | `setupbash/environmenthtmlworks_9.txt` (55.4603) |

#### Case 3: `earth_science` / `106_turn_5` (T5+, delta=+1.0000)
- **Original Query (`T5`):** Are there spots in the Sahara or Thar that have actually stayed dry the longest?
- **Conversation History:** Q: In ancient deserts, how did Pangaea's interior help create the first really dry, non-icy deserts? A: Pangaea's interior became really dry because it was so far from any oceans or seas. Without nearby bodies of water to help balance temperatures and provi...
- **Query (`concat`):** Are there spots in the Sahara or Thar that have actually stayed dry the longest? Conversation History: Q: In ancient deserts, how did Pangaea's interior help create the first really dry, non-icy deserts? A: Pangaea's interior became really dry because it wa...
- **nDCG@10:** `dev_bm25_raw`: 0.0000 | `dev_bm25_concat`: 1.0000
- **Gold Docs:** `not_icy_desert/desert5.txt`

| Rank | `dev_bm25_raw` | `dev_bm25_concat` |
| ---: | :--- | :--- |
| 1 | `coal_under_sahara/Sahara4_45.txt` (38.5035) | `not_icy_desert/desert5.txt` (176.2213) **[GOLD]** |
| 2 | `not_icy_desert/Polar_desert4_8.txt` (38.1432) | `not_icy_desert/permian_php3.txt` (120.9583) |
| 3 | `atmosphere_venus/Venus2_61.txt` (35.3624) | `ocean_continent_divergent_boundary/Plate_tectonics5.txt` (115.2065) |
| 4 | `coal_under_sahara/sahara_mining_the_wounded_breath_of_tuareg_lands2_4.txt` (34.9523) | `propagation_of_sound_after_lightning/what_causes_thunder_htm4.txt` (106.4139) |
| 5 | `moon_collided_with_earth/emm4_15.txt` (34.8260) | `ocean_continent_divergent_boundary/Plate_tectonics1.txt` (106.3810) |
