# 开发失败研究分析初稿

本稿标记为 model_assisted_draft，基于逐题阅读形成规则决策初稿，并请求另一助手抽样核查。成员 C 仍为分类负责人，人工复核状态为 pending_member_c_review。置信度表示证据把握程度。

## 范围与方法

范围为 A 两个开发批次的最终选中技能 selected_val。完整保留 159 行 EM=0 记录，其中 SearchQA 33 行、HotpotQA 126 行。不同题分别为 14 道和 51 道，共 65 道。原 gold、原始响应与原 EM/F1 随来源记录保留。

所有行核对题目、参考、预测、原始 result、response 引用和来源哈希。阅读覆盖所有不同题的题面、gold 与各 seed 最终答案；响应及相关上下文用于定向核验。逐行区分可见症状、诊断初稿、推测原因和不确定状态。模型响应中的自述只作为回答行为证据。

分类不使用 F1 高低作为根因。姓名范围、数字写法、单复数或复合词表述可以使 EM 为零，仅此不足以确认语义判断错误。参考冲突候选继续使用原评分。

## 两种分母

| 数据集 | 失败记录 / selected_val 预测 | 不同失败题 / 固定验证题 |
|---|---:|---:|
| searchqa | 33 / 90 | 14 / 30 |
| hotpotqa | 126 / 450 | 51 / 150 |

跨种子复用同题，159 行不能视作 159 道独立题。下表记录列以该数据集失败行数为分母，题目列以不同失败题数为分母。同题跨 seed 可进入不同类别，故题目列跨类别之和可超过不同失败题总数。

## 可观察症状统计

| 数据集 | 症状 | 记录 / 失败记录 | 不同题 / 不同失败题 |
|---|---|---:|---:|
| searchqa | 名称范围或别名候选 | 6 / 33 | 3 / 14 |
| searchqa | 参考答案成分缺省 | 3 / 33 | 2 / 14 |
| searchqa | 答案范围扩展 | 4 / 33 | 2 / 14 |
| searchqa | 成对或复合答案不完整 | 6 / 33 | 2 / 14 |
| searchqa | 回答类型或目标范围偏移 | 9 / 33 | 5 / 14 |
| searchqa | 实体或属性与参考不一致 | 5 / 33 | 2 / 14 |
| hotpotqa | 名称范围或别名候选 | 28 / 126 | 10 / 51 |
| hotpotqa | 参考答案成分缺省 | 13 / 126 | 5 / 51 |
| hotpotqa | 答案范围扩展 | 16 / 126 | 8 / 51 |
| hotpotqa | 回答类型或目标范围偏移 | 10 / 126 | 5 / 51 |
| hotpotqa | 实体或属性与参考不一致 | 8 / 126 | 7 / 51 |
| hotpotqa | 是非极性与参考不一致 | 10 / 126 | 5 / 51 |
| hotpotqa | 放弃或无法回答声明 | 8 / 126 | 7 / 51 |
| hotpotqa | 参考答案冲突候选 | 3 / 126 | 1 / 51 |
| hotpotqa | 截断后空计分答案 | 1 / 126 | 1 / 51 |
| hotpotqa | 词形或同义表述候选 | 11 / 126 | 5 / 51 |
| hotpotqa | 数量表示或计数范围差异 | 15 / 126 | 6 / 51 |
| hotpotqa | 参考字符串范围差异候选 | 3 / 126 | 1 / 51 |

## 代表性开发证据

- faction & action 与 be/bee 两类词对的最终答案只保留一侧。be/bee 被固定去标点规则连成 bebee，F1=0 也包含格式和复合答案范围因素，证据见逐题 CSV 引用。
- Gibran / Kahlil Gibran、Nicholas Edward Gonzalez / Nicholas Gonzalez 为姓名范围差异；Lake George 与 Lake George, New York 为限定词差异。TCL / Grauman、本名 / 笔名列作等价候选，待 C 核验。
- 开发题 5a76dc5f55429972597f13ec 的上下文给 Carl Sandburg 生于 1878、Lawrence Durrell 生于 1912，三 seed 均据此答 Carl Sandburg，原 gold 却为 Lawrence George Durrell。这是 1 道题、3 行参考冲突候选，原分数保留并请求 C 核实。
- Moloko Plus 的上下文同时有 highball cocktail 和 milk instead of alcohol 描述，其是非偏差留待语境/参考复核。Ghaur 题的角色到种族桥接句缺失，响应自行补足阵营关联，具体归因仍不确定。
- seed 0 的 5ae664e855429908198fa5bc 有原截断标记和空计分答案。其他放弃回答需分别核查题意、证据充分性和桥接过程。

## 复核与交接

下段保留生成初稿时的复核状态。小组后续确认的结论见[实验协议的当前进度](../../../../docs/experiment-protocol.md#验收与当前进度)。

C_owner 为 member C，human_review_status 为 pending_member_c_review。另一助手已对 review-sample.json 的 20 行、8 道题核原开发证据。17 行分类一致，3 行 England/in England 收紧为参考字符串范围差异候选，Nicholas 三行诊断也按实际响应修正文案。抽样为定向选择，助手核查不代表人类一致性或 C 已签字。

从仓库根目录执行 `python outputs/reproduction/summary/development-failure-analysis/generate.py --output-dir review-01`。先交接原始 development-failures 清单及其引用的逐题文件。新报告写入 `outputs/reproduction/reports/development-failure-analysis/review-01/`，再次复算请换一个目录名。

## 技能级诊断初稿

以下是归档技能文本、开发错误及响应的证据对照。观察、局限假设和无法确认项分别列出，身份为 model_assisted_draft。技能中声明的节点和工作流表示提示结构，缺少独立的逐节点执行追踪时，只能据此描述文本结构。

| 数据集 / seed | 技能 SHA 前12位 | 开发 EM=0 / 分母 | 节点 / 工作流 |
|---|---|---:|---:|
| searchqa / 0 | 9a8ec90020a5 | 10 / 30 | 0 / 0 |
| searchqa / 42 | e9f28cf458bf | 10 / 30 | 0 / 0 |
| searchqa / 127 | e9f28cf458bf | 13 / 30 | 0 / 0 |
| hotpotqa / 0 | a2a09a1ff23e | 41 / 150 | 7 / 3 |
| hotpotqa / 42 | 037a81149806 | 41 / 150 | 6 / 4 |
| hotpotqa / 127 | dc21d98165e1 | 44 / 150 | 5 / 1 |

### searchqa seed 0

技能原件 outputs/reproduction/linux-transformers/formal/20261106T062905782349Z-a93345/runs/seed-0/searchqa/selected_val/20261106T064230866151Z-e78842/skills/evaluated.md，SHA-256 为 9a8ec90020a5d5ccc7c4c534efc8f5ee80607e330c969ea0623cc28e5553d1c8。
- 第 6 行原文 1. **Direct Answer Extraction**: The goal is to extract the specific entity, fact, or answer explicitly supported by the provided context. Avoid answering with titles, roles, or descriptive phrases (e.g., do not answer "Sultan of Brunei" for "Sultan Haji Hassanal Bolkiah"; do not answer a location for a person's name). Match the grammatical category and specificity of the gold standard.
- 第 7 行原文 2. **Conciseness**: Answers must be short phrases or single words. Do not include explanations, full sentences, or extra details inside the `<answer>` tags.
- 第 9 行原文 4. **Token Efficiency**: Prioritize brevity in the reasoning trace to ensure the final answer is generated within the output limit. If the context is long, summarize relevant facts briefly before extracting the answer.

**观察**
- 归档内容有4条General Principles，Node Lists和Task Graphs为空。
- 最终答案仍出现字谜词对只保留一侧、Oklahoma后附state park等取答范围差异。

**局限假设**
- 泛化的实体提取、简洁与匹配具体性指导，与字谜复合答案及不完整题面的目标范围存在适配局限。

**无法确认**
- 未定义图节点这一结构观察不能直接解释某一条错误；没有受控反事实比较证明某条指导导致失败。

开发证据 8065f2e8639848f5b2f16a4f2877b7c2（action），f03757766e034c539bf2595428c03626（bee），b7e3d45f77bd4a4db768505fc4726592（Oklahoma state park）。逐题 result/response 路径见 skill-diagnosis.json 和 CSV。

### searchqa seed 42

技能原件 outputs/reproduction/linux-transformers/formal/20261106T062905782349Z-a93345/runs/seed-42/searchqa/selected_val/20261106T065821369670Z-21dba9/skills/evaluated.md，SHA-256 为 e9f28cf458bf8a6d61a858f9dbbeefd4a0d4a3c29f20caa1a7df4bd906851f21。
- 第 5 行原文 ### General Principles
- 第 20 行原文 ## Node Lists
- 第 26 行原文 ## Task Graphs

**观察**
- General Principles为空，Node Lists和Task Graphs也为空，保留的是通用图执行说明。
- 开发响应包含影片题答Yes、人物题答Yes及长公园描述。

**局限假设**
- 这一归档缺少任务特定约束，类型和范围选择的具体责任主要落在模型对题面与上下文的理解上。

**无法确认**
- 不能从空模板和错误并存断言空模板具有负因果效应。

开发证据 32a66c67a8d7490b8572387d8f1d762a（Yes），c7bd32aee95f485d85d0b6749d542c51（Yes），b7e3d45f77bd4a4db768505fc4726592（Cherokee Landing State Park is a 146-acre state park in Cherokee County, Oklahoma, located near Park Hill and south of Tahlequah on Lake Tenkiller, featuring RV hookups and campsites.）。逐题 result/response 路径见 skill-diagnosis.json 和 CSV。

### searchqa seed 127

技能原件 outputs/reproduction/linux-transformers/formal/20261106T062905782349Z-a93345/runs/seed-127/searchqa/selected_val/20261106T071245266854Z-171a5f/skills/evaluated.md，SHA-256 为 e9f28cf458bf8a6d61a858f9dbbeefd4a0d4a3c29f20caa1a7df4bd906851f21。
- 第 5 行原文 ### General Principles
- 第 20 行原文 ## Node Lists
- 第 26 行原文 ## Task Graphs

**观察**
- 技能SHA与seed42相同，General Principles、节点和工作流均为空。
- 出现口号复述、Mulberry缺Street及本名/笔名候选等不同症状。

**局限假设**
- 同一模板跨seed产生多种症状，表明仅按一个总错误标签解释该技能不足。

**无法确认**
- 这些跨seed观察没有隔离生成随机性与上下文歧义，不能提供节点级归因。

开发证据 52ac78645e144b4598958d67920617dc（Boogity boogity boogity! Let's go racing boys），ede0705d606d4435a300e06beab2322f（Mulberry），dc2add9004fd40e69fcbd2eea80c513c（Charles Lutwidge Dodgson）。逐题 result/response 路径见 skill-diagnosis.json 和 CSV。

### hotpotqa seed 0

技能原件 outputs/reproduction/linux-transformers/provisional-hotpotqa/20261105T072112040851Z-f6995e/runs/seed-0/hotpotqa/selected_val/20261105T083824685683Z-83916f/skills/evaluated.md，SHA-256 为 a2a09a1ff23e70402f4c55becf602262b153c4b8edcd31df0d56c7f6625c2796。
- 第 11 行原文 - **Entity Consistency**: Ensure the entity name remains consistent across hops (e.g., "John" vs. "Mr. John").
- 第 13 行原文 - **Conciseness**: The final output must be wrapped in `<answer>...</answer>` tags and be minimal.
- 第 35 行原文 From the intermediate passage, locate the sentence containing the intermediate entity and extract the next entity in the chain or the final attribute requested. Ensure the extraction includes full names, nicknames, or specific titles mentioned in the text.
- 第 41 行原文 Return the identified target entity or attribute inside `<answer>...</answer>` tags. If the chain is broken, return `<answer>not found</answer>`.

**观察**
- 文本定义7个节点、3类工作流，含Entity Tracing、Direct Attribute Extraction、Comparison。
- 同时要求minimal最终答案和抽取full names；实际预测省略Edward、R.等姓名成分。
- 1条原记录截断且计分答案为空，属于可确认的输出预算症状。

**局限假设**
- 最小化答案与保留完整名称的指导存在需要解释的取答粒度张力，可能与姓名范围现象相关。

**无法确认**
- 指导文本的张力没有证明是省略名字或截断的因果来源；缺少逐节点执行日志。

开发证据 5a74558455429979e2882906（Nicholas Gonzalez），5a771be45542993569682cc4（Louis Litif），5ae664e855429908198fa5bc（）。逐题 result/response 路径见 skill-diagnosis.json 和 CSV。

### hotpotqa seed 42

技能原件 outputs/reproduction/linux-transformers/provisional-hotpotqa/20261105T072112040851Z-f6995e/runs/seed-42/hotpotqa/selected_val/20261105T094958311547Z-6d48fe/skills/evaluated.md，SHA-256 为 037a81149806f9b1c4fde0067b352a29732b36f67cd4ef3d2917fb6b372b5729。
- 第 13 行原文 1. **Evidence-Only**: Derive answers strictly from the provided passages. Do not hallucinate facts.
- 第 15 行原文 3. **Conciseness**: The final answer must be minimal and directly address the question.
- 第 39 行原文 Combine the traced facts to construct a logical chain or comparison. Verify that every step in the chain is explicitly supported by the text. If the chain is broken, stop and report insufficient evidence.
- 第 74 行原文 ### Verification Check

**观察**
- 文本定义6个节点、4种工作流，含比较和Verification Check；要求每一步显式证据，断链报告证据不足。
- fresco/Torres与Moloko Plus响应反复把缺少显式标签当作不能确认的依据。导演题回答列出多位导演，含参考的Zack Snyder与其他候选。

**局限假设**
- 严格显式证据要求与自然语言概念边界可能共同影响放弃或否定回答，但需同时考虑题面和参考答案的歧义。

**无法确认**
- 不能仅凭响应中复述strict context把其因果归给某一条技能约束。

开发证据 5ade1d7955429975fa854e63（No），5addb3955542995b365fab65（No），5a80eba555429938b6142251（Sam Raimi, Zack Snyder, and James Wan）。逐题 result/response 路径见 skill-diagnosis.json 和 CSV。

### hotpotqa seed 127

技能原件 outputs/reproduction/linux-transformers/provisional-hotpotqa/20261105T072112040851Z-f6995e/runs/seed-127/hotpotqa/selected_val/20261105T105001115051Z-8b7e97/skills/evaluated.md，SHA-256 为 dc21d98165e1f58bcf0d05b20240bf58de427bd34406ad96a05b7771d0a1a2f5。
- 第 11 行原文 - **Context Isolation**: Only use facts explicitly stated in the provided passages. If a fact is missing, the answer cannot be constructed.
- 第 12 行原文 - **Entity Resolution**: Normalize entity names (e.g., synonyms, partial matches) when linking entities across different passage titles.
- 第 41 行原文 - If the chain is broken or insufficient, flag the query as unanswerable based on current context.
- 第 44 行原文 - Combine the validated facts from the reasoning chain into a coherent sentence.

**观察**
- 文本定义5个节点、1个Multi-Hop Entity Chain工作流；要求显式上下文、实体归一化、断链unanswerable，合成步骤写coherent sentence。
- Little Rock题响应把比赛段落中的队伍绑定成Purdue，随后输出Unanswerable；Ghaur题承认缺桥接事实却补充阵营推断。
- 与其他seed一样存在姓名缩写和额外答案范围现象。

**局限假设**
- 实体链接/链条验证的文字要求没有保证响应中的主语绑定正确；断链策略可能放大桥接不确定时的放弃回答。

**无法确认**
- 图只有一种工作流是结构观察，不能据此确定比较或直接题失败；缺少图节点执行的独立追踪。

开发证据 5ac4d0ab5542997ea680cac0（Unanswerable），5abbcebf554299642a094b4c（Eternals），5a74558455429979e2882906（Nicholas Gonzalez）。逐题 result/response 路径见 skill-diagnosis.json 和 CSV。
