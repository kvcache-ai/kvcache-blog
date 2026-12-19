---
# Netlify redirects the former archives. Hugo's dev server uses a redirect template.
_build:
  render: never
cascade:
  - _target:
      environment: production
    outputs: [RSS]
  - _build:
      list: never
---
