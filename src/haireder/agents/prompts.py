"""Render template fields once and keep Jira code blocks inside their endpoint."""

import json
import re

from haireder.taxonomy import NO_LINK, active_taxonomy


_FIELD = re.compile(
    r"(?P<fence>`{3,})text\n\{\{(?P<endpoint>issue_[ij]_text)\}\}\n(?P=fence)"
    r"|\{\{(?P<name>\w+)\}\}"
)


def render_role_template(template, row, **fields):
    if "{{label_definitions}}" in template or "{{example_label}}" in template:
        taxonomy = active_taxonomy()
        fields.update(
            label_definitions="\n".join(
                (
                    f"- `{label}`: {taxonomy.label_definitions[label]}"
                    if NO_LINK in taxonomy.labels
                    else f"- `{label}`"
                )
                for label in taxonomy.labels
            ),
            example_label=json.dumps(
                taxonomy.labels[1] if len(taxonomy.labels) > 1 else taxonomy.labels[0],
                ensure_ascii=False,
            )[1:-1],
        )
    fields.update(
        issue_i_text=row["issue_i"].get("text", ""),
        issue_j_text=row["issue_j"].get("text", ""),
    )

    def substitute(match):
        if match["endpoint"] is None:
            return fields.get(match["name"], match[0])
        value = fields[match["endpoint"]]
        longest = max((len(s) for s in re.findall(r"`+", value)), default=0)
        fence = "`" * max(len(match["fence"]), longest + 1)
        return f"{fence}text\n{value}\n{fence}"

    return _FIELD.sub(substitute, template).rstrip() + "\n\nJSON Output:\n"
