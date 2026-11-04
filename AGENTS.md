# Repository guidance

## Documentation and comments

- Describe the behavior, inputs, outputs, and decisions relevant to the reader.
- Treat routine infrastructure as an implementation detail. Do not repeat
  that a component uses Goggles, NumPy, Hydra, or another dependency in
  experiment guides, configuration comments, docstrings, or test summaries.
- Name a dependency when the reader needs its API, configuration, format,
  or a specific limitation. Keep logging setup and lifecycle guidance in
  `docs/guides/observability.md` and the logging coding standards.
- Explain what is recorded and how to use it. Do not add paragraphs that
  merely credit the logger or describe handler ownership beside every output.
- Describe a component directly. Keep file-location inventories in indexes;
  avoid prose whose only purpose is to say that something lives elsewhere.
- Keep comments and docstrings short. Explain a non-obvious constraint or
  behavior instead of narrating the implementation or repeating a type hint.
- Use plain ASCII equivalents for symbols: `->` for arrows, `...` for
  ellipses, straight quotes, and `-` or `--` for dashes. This applies to
  documentation, comments, docstrings, and log/error messages. Follow
  `docs/standards/code-clarity.md` for math notation and character conventions.
- When fixing a documentation review, check related prose for the same issue.
  Preserve commands, configuration keys, and operational constraints readers
  need to run the software.
