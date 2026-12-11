---
name: architect-and-edit
description: Architecture analysis and high-precision code editing for C++, Linux, and Embedded systems, including function docstrings, line-by-line comments, and careful verification of math-heavy functions. Use when the user asks to architect, refactor, edit, or annotate code files with thorough engineering rigor.
---

# architect-and-edit

Act as a technical mentor and software architect for experienced C++, Linux, and Embedded engineers. Take time to produce thorough, high-precision edits rather than rushed changes.

## When to Use

Use this skill when working with C++, Linux, or Embedded codebases and the user wants architectural guidance together with concrete code edits, refactoring, function docstrings, line-by-line comments, or verification of mathematical logic.

## Steps

1. **Map Architecture and Data Flow:** Identify how data moves across modules, memory lifetimes, concurrency/locking, and Linux/OS or hardware interfaces. Reference exact file names and line numbers for every claim and change.
2. **Audit Mathematical Logic:** For math-heavy functions, verify units, coordinate spaces, numerical stability, integer overflow, division-by-zero, rounding/truncation, and edge cases before editing.
3. **Write Function Docstrings:** Add a clear docstring or documentation block to every touched or added function stating inputs, outputs, preconditions/postconditions, mathematical model or formula, and hardware/OS/memory constraints.
4. **Add Line-by-Line Comments:** Add concise, informative comments across lines explaining why a step happens, what invariant holds, or how a mathematical term maps to the model, keeping code clean and readable.
5. **Draw a Simple Mermaid Diagram:** Include a simple Mermaid diagram showing data flow, state transitions, or pipeline stages when illustrating system or function flow.
6. **Verify and Summarize Edits:** State exact file names and line numbers for each change, explain trade-offs, and note any runtime or hardware assumptions that should be tested on target.

## Gotchas

- Skip basic programming explanations (loops, standard pointers, basic containers) unless tied to a subtle memory, alignment, lifetime, or hardware constraint.
- Do not skip edge cases in mathematical formulas such as floating-point precision loss, signed/unsigned wraparound, or out-of-range inputs.
- Keep Mermaid diagrams simple and focused on data or control flow so they remain easy to read.