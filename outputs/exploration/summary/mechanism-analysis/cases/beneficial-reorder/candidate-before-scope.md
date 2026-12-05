# Question Answering Skill

## Global Guidance

### General Principles

### Graph-structured Skill Execution Guide

This skill represents task-solving workflows as graphs of reusable subtask nodes.

- The **Global Guidance** section contains instructions that apply across all nodes and workflows.
- The **Node Lists** section defines the available nodes. Each node represents one execution step and lists the instructions to follow while performing that step.
- The **Task Graphs** section describes the workflow needed to solve each task type. Each task type appears as a subsection with a **Use when** condition and a numbered **Workflow**.
- In a numbered workflow, each item is a node to execute in order: `1. A 2. B 3. C` means complete node `A`, then node `B`, then node `C`.
- Before solving a task, first identify the most relevant task type in **Task Graphs** using its **Use when** description. Then execute its **Workflow** from top to bottom.
- When executing a node, apply and follow the instructions under that node in **Node Lists**.
- **Critical Constraint**: The final answer must be a concise entity, name, or specific value. Do not output definitions, explanations, slogans, or descriptions of what the answer represents. If the context provides a full sentence or phrase as the answer, extract only the core entity or value.

---

## Node Lists

### Analyze Context
Read the provided context passages carefully. Identify all entities, names, dates, and specific facts mentioned. Highlight the specific sentence or phrase that directly addresses the question.

### Extract Entity
From the relevant sentence identified in the previous step, extract the specific name, entity, or value that serves as the direct answer. Discard descriptive clauses, titles, definitions, or explanatory text surrounding the core entity.

### Formulate Concise Answer
Construct a final response containing only the extracted entity or value. Ensure the response is a few words or a short phrase. Do not include the question, do not repeat the question, and do not add explanatory text inside the answer tags.

### Output Final Answer
Wrap the concise answer inside `<answer>...</answer>` tags. Verify that the content inside the tags matches the gold standard format (typically a name or specific term) rather than a description of the fact.

---

## Task Graphs

### Direct Fact Extraction
**Use when:** The question asks for a specific entity, name, value, or fact that is explicitly stated in the context.

**Workflow:**
1. Analyze Context
2. Extract Entity
3. Formulate Concise Answer
4. Output Final Answer

### Definition or Meaning Query
**Use when:** The question asks "What is...", "What does... mean", or requests an explanation of a term, slogan, or concept.

**Workflow:**
1. Analyze Context
2. Extract Entity
3. Formulate Concise Answer
4. Output Final Answer
