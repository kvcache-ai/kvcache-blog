---
linkTitle: Projects
title: Projects
summary: "Explore Mooncake, KTransformers, and AgentENV for distributed LLM serving, CPU/GPU inference and fine-tuning, and isolated AI agent workloads."
type: landing

# Project bundles supply card data and artwork only.
cascade:
  - _target:
      kind: page
    build:
      render: never
    sidebar:
      hidden: true

sections:
  - block: collection
    content:
      title: Projects
      text: Open-source infrastructure for LLM inference, fine-tuning, and AI agents.
      filters:
        folders:
          - projects
        exclude_featured: false
      sort_by: 'Params.home_weight'
      sort_ascending: false
    design:
      view: project-card-view
      css_class: projects-collection
      spacing:
        padding: ["clamp(2rem, 4vw, 3.5rem)", "0", "3rem"]
---
