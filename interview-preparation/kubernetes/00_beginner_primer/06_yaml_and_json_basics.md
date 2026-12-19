[← Back to index](../README.md)

# 0.6 YAML and JSON basics

Kubernetes is configured with text files in **YAML** (or JSON; YAML is just a friendlier way to write the same data).

**The only 4 ideas you need:**
1. **Key-value:** `name: web` (colon, then a space).
2. **Nesting by indentation (spaces, never tabs):** children are indented under parents.
3. **Lists:** each item starts with `- `.
4. **Strings vs numbers vs booleans:** `8080` is a number, `"8080"` is a string, `true` is a boolean, `"true"` is a string. Wrap in quotes when unsure.

The same data in YAML and JSON:
```yaml
person:
  name: Asha
  age: 30
  languages:
    - python
    - go
```
```json
{"person": {"name": "Asha", "age": 30, "languages": ["python", "go"]}}
```
Multiple objects in one file are separated by a line with `---`. `#` starts a comment.

---

[← Previous: 0.5 Networking basics from zero](../00_beginner_primer/05_networking_basics_from_zero.md) | [Index](../README.md) | [Next: 0.7 Glossary (A to Z) →](../00_beginner_primer/07_glossary_a_to_z.md)
