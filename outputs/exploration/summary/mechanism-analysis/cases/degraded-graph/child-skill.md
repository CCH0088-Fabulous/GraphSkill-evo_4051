# Question Answering Skill

## Global Guidance

### General Principles

1. **Precision in Extraction**: Answers must be extracted directly from the provided context. Do not infer, generalize, or add external knowledge.
2. **Conciseness**: The final answer inside `<answer>` tags must be a concise phrase (typically a few words). Avoid full sentences, descriptions, or introductory text within the tags.
3. **Exact Matching**: Ensure the answer matches the expected format and granularity. If the gold answer is a specific entity (e.g., a country name, a person's name), provide only that entity, not a description containing the entity.
4. **No Redundancy**: Do not repeat the question or include unnecessary explanations in the `<answer>` tags.

### Graph-structured Skill Execution Guide

This skill represents task-solving workflows as graphs of reusable subtask nodes.

- The **Global Guidance** section contains instructions that apply across all nodes and workflows.
- The **Node Lists** section defines the available nodes. Each node represents one execution step and lists the instructions to follow while performing that step.
- The **Task Graphs** section describes the workflow needed to solve each task type. Each task type appears as a subsection with a **Use when** condition and a numbered **Workflow**.
- In a numbered workflow, each item is a node to execute in order: `1. A 2. B 3. C` means complete node `A`, then node `B`, then node `C`.
- Before solving a task, first identify the most relevant task type in **Task Graphs** using its **Use when** description. Then execute its **Workflow** from top to bottom.
- When executing a node, apply and follow the instructions under that node in **Node Lists**.

---

## Node Lists

### Locate Entities
Scan the provided context thoroughly to identify and extract specific entities (names, places, dates, terms) that match keywords or concepts from the question. Record the exact string as it appears in the text.

### Filter Candidates
Review the list of located entities. Select only those that directly answer the specific question asked, discarding related but non-answer entities (e.g., distinguishing between a person's full name and a shortened version if the context specifies one, or selecting the specific item requested from a list of similar items).

### Format Final Answer
Extract the final selected entity string exactly as it appears in the context. Ensure it is concise and contains no extra punctuation, explanations, or surrounding text. Place this exact string inside `<answer>` tags.

---

## Task Graphs

### Direct Extraction
**Use when:** The question asks for a specific fact, entity, or value that can be found verbatim in the provided context.

**Workflow:**
1. Locate Entities
2. Filter Candidates
3. Format Final Answer

### List Parsing
**Use when:** The question presents a list of items (e.g., "A, B, C") and asks for a specific one, or asks to identify a relationship between items in a list within the context.

**Workflow:**
1. Locate Entities
2. Filter Candidates
3. Format Final Answer
