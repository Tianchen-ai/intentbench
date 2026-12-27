{% assign source = "](https://github.com/Tianchen-ai/intentbench/blob/main/docs/" %}
{% assign full_url = source | append: "https://" %}
{% assign parent = source | append: "../" %}
{% assign english = source | append: "README.md)" %}
{% assign chinese = source | append: "README.zh-CN.md)" %}
{% assign images = source | append: "assets/" %}
{% assign starten = source | append: "start.md)" %}
{% assign startzh = source | append: "start.zh-CN.md)" %}
{% assign targetsen = source | append: "targets.md)" %}
{% assign targetszh = source | append: "targets.zh-CN.md)" %}
{% assign methodsen = source | append: "methods.md)" %}
{% assign methodszh = source | append: "methods.zh-CN.md)" %}
{% assign extensionen = source | append: "extension.md)" %}
{% assign extensionzh = source | append: "extension.zh-CN.md)" %}
{% if page.lang == "zh" %}
*[目录](/intentbench/zh/wiki/)* · [首次运行](/intentbench/zh/wiki/start/) · [评测指南](/intentbench/zh/) · [设备配置](/intentbench/zh/wiki/targets/) · [计时和归因](/intentbench/zh/wiki/methods/) · [接入新程序](/intentbench/zh/wiki/extension/)
{% else %}
*[Wiki](/intentbench/wiki/)* · [First run](/intentbench/wiki/start/) · [Handbook](/intentbench/) · [Device setup](/intentbench/wiki/targets/) · [Measurement](/intentbench/wiki/methods/) · [Extension](/intentbench/wiki/extension/)
{% endif %}

{{ manual
  | replace: "](", source
  | replace: full_url, "](https://"
  | replace: parent, "](https://github.com/Tianchen-ai/intentbench/blob/main/"
  | replace: english, "](/intentbench/)"
  | replace: chinese, "](/intentbench/zh/)"
  | replace: images, "](/intentbench/assets/"
  | replace: starten, "](/intentbench/wiki/start/)"
  | replace: startzh, "](/intentbench/zh/wiki/start/)"
  | replace: targetsen, "](/intentbench/wiki/targets/)"
  | replace: targetszh, "](/intentbench/zh/wiki/targets/)"
  | replace: methodsen, "](/intentbench/wiki/methods/)"
  | replace: methodszh, "](/intentbench/zh/wiki/methods/)"
  | replace: extensionen, "](/intentbench/wiki/extension/)"
  | replace: extensionzh, "](/intentbench/zh/wiki/extension/)"
}}

---

{% if page.lang == "zh" %}
[返回目录](/intentbench/zh/wiki/) · [示例](https://github.com/Tianchen-ai/intentbench/tree/main/examples) · [PyPI](https://pypi.org/project/intentbench/)
{% else %}
[Wiki index](/intentbench/wiki/) · [Examples](https://github.com/Tianchen-ai/intentbench/tree/main/examples) · [PyPI](https://pypi.org/project/intentbench/)
{% endif %}
