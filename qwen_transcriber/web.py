"""Browser upload on localhost, with one inference request at a time."""
from flask import Flask, abort, render_template_string, request


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>本地 Qwen 转写</title>
<style>
body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#172a31;background:#f4f7f8;margin:32px auto;padding:0 18px;max-width:850px}
form,section{border:1px solid #ced9de;border-radius:10px;background:#fff;margin:18px 0;padding:20px}
label{display:block;margin:0 0 12px}input,button{font:inherit;max-width:100%}
input[type=text]{display:block;width:95%;padding:6px}button{background:#075961;color:white;border:0;border-radius:5px;padding:7px 18px}
pre{white-space:pre-wrap;overflow-wrap:anywhere}p[role=alert]{color:#a12228}
</style>
<main>
<h1>本地 Qwen 转写</h1>
<form method="post" enctype="multipart/form-data">
<label>音频或视频<br><input name="media" type="file" required accept="audio/*,video/*,.m4a,.mp4,.mkv,.flac,.wav"></label>
{% if correction_enabled %}<label>场景和术语（可选）<input type="text" name="context" value="{{ context }}" maxlength="500"></label>{% endif %}
<button type="submit">开始转写</button>
</form>
{% if error %}<p role="alert">{{ error }}</p>{% endif %}
{% if report %}
<section><h2>原始转写</h2><pre id="raw">{{ report.raw_text }}</pre></section>
{% if report.correction %}
<section><h2>纠错结果</h2><pre id="corrected">{{ report.correction.text }}</pre>
<details><summary>字符替换记录</summary><pre>{{ report.correction | tojson(indent=2) }}</pre></details></section>
{% endif %}{% endif %}
</main></html>"""


def serve(transcribe, default_context, correction_enabled, port):
    app = Flask(__name__)
    app.config.update(TRUSTED_HOSTS=['127.0.0.1', 'localhost'], MAX_CONTENT_LENGTH=2 * 1024**3)

    @app.route('/', methods=['GET', 'POST'])
    def upload():
        report = error = None
        context = default_context
        status = 200
        if request.method == 'POST':
            if request.headers.get('Sec-Fetch-Site') not in (None, 'none', 'same-origin'):
                abort(403)
            context = request.form.get('context', default_context)[:500]
            media = request.files.get('media')
            if not media or not media.filename:
                error, status = '请选择一个音频或视频文件。', 400
            else:
                try:
                    report = transcribe(media.stream, context=context)
                except (ValueError, OSError) as exc:
                    error, status = f'无法读取音频：{exc}', 400
                except (RuntimeError, MemoryError) as exc:
                    error, status = f'转写失败：{exc}', 500
        return render_template_string(PAGE, report=report, error=error, context=context,
                                      correction_enabled=correction_enabled), status

    app.run(host='127.0.0.1', port=port, threaded=False, use_reloader=False)
