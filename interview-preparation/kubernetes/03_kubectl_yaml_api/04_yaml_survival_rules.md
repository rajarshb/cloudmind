[← Back to index](../README.md)

# 3.4 YAML survival rules

**Why these rules matter:** nearly every beginner error is indentation or quoting. Remember: **spaces only**, a list item starts with `- `, and **quote values that look like numbers/booleans but must be text**, e.g., environment variable values: `value: "8080"`, `value: "true"`. (Kubernetes expects env var values to be strings; an unquoted number causes an error like "cannot unmarshal number into ... value of type string.")

- Indent with **spaces**, never tabs. Lists use `-`. `key: value` needs a space after the colon.
- Multi-doc files separated by `---`.
- Strings that look like other types must be quoted: `"true"`, `"1.10"`, `"0123"`, `"on"`. (Env var values must be strings, a classic error `cannot unmarshal number into Go struct field EnvVar.value of type string`.)
- Multi-line: `|` keeps newlines, `>` folds them.
- Anchors/aliases (`&`, `*`) work in YAML but are not preserved by the API server; use Helm/Kustomize for reuse.

---

[← Previous: 3.3 kubectl essentials](../03_kubectl_yaml_api/03_kubectl_essentials.md) | [Index](../README.md) | [Next: 3.5 Package/template tools →](../03_kubectl_yaml_api/05_package_template_tools.md)
