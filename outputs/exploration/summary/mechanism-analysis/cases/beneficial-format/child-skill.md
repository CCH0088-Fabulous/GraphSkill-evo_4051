# Question Answering Skill

## Global Guidance

### General Principles

1. **Precision in Extraction**: Answers must be extracted directly from the provided context. Do not infer, generalize, or add external knowledge.
2. **Exact Format Matching**: The content inside `<answer>` tags must match the gold answer's **exact wording, granularity, and level of detail**. If the gold answer is a specific entity (e.g., "shanty", "George Bush", "Minsk"), provide that exact string or one of its listed variants. Do not expand abbreviations, add middle initials, or append descriptive labels (e.g., do not answer "George H. W. Bush" if the gold is "George Bush").
3. **Conciseness**: The final answer inside `<answer>` tags must be a concise phrase (typically a few words). Avoid full sentences, descriptions, or introductory text within the tags.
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



---

## Task Graphs
