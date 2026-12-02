"""Download a Douyin video and extract its complete audio track."""
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


SITE = 'https://snaptik.fi'
HEADERS = {
    'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                   '(KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36'),
    'Referer': SITE + '/zh',
}
LINK = re.compile(r'https?://(?:www\.)?douyin\.com/video/\d+|https?://v\.douyin\.com/[A-Za-z0-9_-]+/?', re.I)


def parse_links(text):
    """Extract supported links from pasted share messages, preserving order."""
    links = []
    for match in LINK.finditer(text):
        url = match.group()
        parts = urlsplit(url)
        if parts.hostname.lower() == 'v.douyin.com':
            url = 'https://v.douyin.com/' + parts.path.strip('/') + '/'
        else:
            url = 'https://www.douyin.com/video/' + parts.path.rsplit('/', 1)[-1]
        if url not in links:
            links.append(url)
    return links


def audio_details(path, cancel):
    import av

    duration = 0.0
    with av.open(str(path)) as container:
        if not container.streams.audio or container.streams.video:
            raise ValueError('下载结果不是仅含音轨的音频文件。')
        format_name = container.format.name
        for frame in container.decode(audio=0):
            if cancel.is_set():
                raise InterruptedError('已停止下载。')
            duration += frame.samples / frame.sample_rate
    if duration <= 0:
        raise ValueError('下载的音频没有可解码的内容。')
    suffix = '.mp3' if 'mp3' in format_name else '.wav' if 'wav' in format_name else '.m4a'
    return duration, suffix


def extract_video_audio(video_path, audio_path, cancel):
    """Remux AAC/MP3 without quality loss; decode other codecs to PCM WAV."""
    import av

    with av.open(str(video_path)) as source:
        if not source.streams.video or not source.streams.audio:
            raise ValueError('下载的视频没有可用音轨，无法生成语音转写输入。')
        stream = source.streams.audio[0]
        expected_duration = float(stream.duration * stream.time_base) if stream.duration else None
        codec = stream.codec_context.name
        if codec in ('aac', 'mp3', 'mp3float'):
            output_format, suffix = ('ipod', '.m4a') if codec == 'aac' else ('mp3', '.mp3')
            with av.open(str(audio_path), 'w', format=output_format) as target:
                output = target.add_stream_from_template(stream)
                for packet in source.demux(stream):
                    if cancel.is_set():
                        raise InterruptedError('已停止下载。')
                    if packet.dts is not None:
                        packet.stream = output
                        target.mux(packet)
        else:
            suffix = '.wav'
            with av.open(str(audio_path), 'w', format='wav') as target:
                output = target.add_stream('pcm_s16le', rate=stream.codec_context.sample_rate)
                output.layout = stream.codec_context.layout
                resampler = av.AudioResampler(format='s16', layout=output.layout, rate=output.rate)
                for frame in source.decode(stream):
                    if cancel.is_set():
                        raise InterruptedError('已停止下载。')
                    for converted in resampler.resample(frame):
                        for packet in output.encode(converted):
                            target.mux(packet)
                for converted in resampler.resample(None):
                    for packet in output.encode(converted):
                        target.mux(packet)
                for packet in output.encode(None):
                    target.mux(packet)
    duration, detected_suffix = audio_details(audio_path, cancel)
    if expected_duration and abs(duration - expected_duration) > max(0.75, expected_duration * 0.01):
        raise ValueError('提取音频的时长与视频音轨不符，未保存不完整的音频。')
    if detected_suffix != suffix:
        raise ValueError('提取音频的实际格式与预期不符。')
    return duration, suffix


def audio_filename(title, video_id):
    # Keep title-derived names legal on Windows and leave room for long folder paths.
    title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', title)
    title = re.sub(r'\s+', ' ', title).strip(' .')[:72].rstrip(' .') or '抖音音频'
    return f'{title} [{video_id}]'


def download_audio(url, destination, cancel):
    links = parse_links(url)
    if len(links) != 1 or links[0] != url:
        raise ValueError('请输入一个有效的抖音视频链接。')
    if cancel.is_set():
        raise InterruptedError('已停止下载。')
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    request = Request(SITE + '/api/tiktok', data=json.dumps({'url': url}).encode('utf-8'),
                      headers={**HEADERS, 'Content-Type': 'application/json', 'Origin': SITE})
    try:
        with urlopen(request, timeout=45) as response:
            info = json.load(response)
        if cancel.is_set():
            raise InterruptedError('已停止下载。')
        title = info.get('title') or info.get('description')
        links = info.get('download_link') or {}
        # The mp3 endpoint can be the reusable music track, not the video's sound.
        media_url = links.get('no_watermark') or links.get('watermark')
        video_id = str((info.get('statistics') or {}).get('aweme_id') or '')
        if not video_id and '/video/' in url:
            video_id = url.rsplit('/', 1)[-1]
        if not isinstance(title, str) or not title.strip() or not video_id.isdigit():
            raise ValueError('网站未返回视频标题和编号，请确认链接可正常打开。')
        if '/video/' in url and video_id != url.rsplit('/', 1)[-1]:
            raise ValueError('网站返回的视频编号与请求链接不一致。')
        if not isinstance(media_url, str) or urlsplit(media_url).scheme not in ('https', 'http'):
            raise ValueError('网站没有提供此视频的下载链接，不能用背景音乐代替视频音轨。')
        stem = audio_filename(title, video_id)
        with NamedTemporaryFile(dir=destination, prefix='.audio-', suffix='.part', delete=False) as file:
            temporary = Path(file.name)
        extracted = None
        try:
            started = monotonic()
            with urlopen(Request(media_url, headers=HEADERS), timeout=30) as response, temporary.open('wb') as output:
                while True:
                    if cancel.is_set():
                        raise InterruptedError('已停止下载。')
                    if monotonic() - started > 180:
                        raise TimeoutError('视频下载超时，请稍后重试。')
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    output.write(chunk)
            with NamedTemporaryFile(dir=destination, prefix='.extracted-', suffix='.part', delete=False) as file:
                extracted = Path(file.name)
            duration, suffix = extract_video_audio(temporary, extracted, cancel)
            if cancel.is_set():
                raise InterruptedError('已停止下载。')
            target = destination / (stem + suffix)
            number = 2
            while target.exists():
                target = destination / f'{stem}_{number}{suffix}'
                number += 1
            extracted.rename(target)
        finally:
            temporary.unlink(missing_ok=True)
            if extracted is not None:
                extracted.unlink(missing_ok=True)
    except HTTPError as error:
        raise RuntimeError(f'SnapTik 下载服务返回 HTTP {error.code}，请稍后重试或在网站检查链接。') from error
    except URLError as error:
        raise RuntimeError(f'无法连接音频下载服务。{error.reason}') from error
    except (json.JSONDecodeError, TypeError, AttributeError) as error:
        raise ValueError('网站返回了无法识别的下载信息。') from error
    return {'title': title.strip(), 'source_url': 'https://www.douyin.com/video/' + video_id,
            'audio_path': str(target), 'duration_seconds': round(duration, 3)}
