import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from .correction import correct


def write_report(path, report):
    # Publish a complete JSON only after all file operations have succeeded.
    path = path.resolve()
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.close()
            os.replace(tmp, path)
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(prog='python -m qwen_transcriber')
    sub = parser.add_subparsers(dest='command', required=True)
    commands = {}
    for name in ('file', 'web', 'dictate', 'correct'):
        command = commands[name] = sub.add_parser(name)
        command.add_argument('--context', default='', help='Topic and optional known spellings for the corrector')
        command.add_argument('--correction-port', type=int, default=8123)
        if name != 'correct':
            command.add_argument('--model', choices=('qwen17', 'whisper-turbo', 'qwen06', 'fun-nano'), default='qwen17')
            command.add_argument('--checkpoint', type=Path, help='Local weights directory')
            command.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
            command.add_argument('--chunk-seconds', type=int)
            command.add_argument('--correct', action='store_true', help='Use the optional local correction server')
    for name in ('file', 'correct'):
        commands[name].add_argument('input', type=Path)
        commands[name].add_argument('--out', type=Path, help='Write a JSON report')
    commands['file'].add_argument('--audio-track', type=int, default=0)
    commands['web'].add_argument('--port', type=int, default=7860)
    commands['dictate'].add_argument('--key', type=int, choices=range(6, 13), default=8)
    commands['dictate'].add_argument('--batch', action='store_true', help='Recognize only after releasing the hotkey')
    commands['dictate'].add_argument('--vllm-port', type=int, help='Use a local Qwen3-ASR realtime vLLM service')
    commands['dictate'].add_argument('--json-events', action='store_true', help=argparse.SUPPRESS)
    for name in ('dictate', 'file'):
        commands[name].add_argument('--asr-port', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    if args.command in ('file', 'correct'):
        if not args.input.is_file():
            parser.error('Input must be an existing file.')
        if args.out and (args.out.resolve() == args.input.resolve()
                         or (args.out.exists() and args.out.samefile(args.input))):
            parser.error('Output cannot overwrite the input file.')
    if not 1 <= args.correction_port <= 65535:
        parser.error('Invalid correction server port.')
    if args.command == 'correct':
        source = args.input.read_text(encoding='utf-8')
        report = {'raw_text': source, 'correction': correct(source, args.context, args.correction_port)}
        if args.out:
            write_report(args.out, report)
        print(report['correction']['text'])
        if report['correction']['rejected']:
            print('Some edits were rejected. See the JSON report for details.', file=sys.stderr)
        return
    if args.command == 'dictate' and sys.platform != 'win32':
        parser.error('Dictation hotkeys are supported on Windows.')
    if args.chunk_seconds is not None and args.chunk_seconds < 1:
        parser.error('--chunk-seconds must be positive')
    vllm_realtime = args.command == 'dictate' and args.vllm_port is not None
    service_asr = getattr(args, 'asr_port', None)
    if vllm_realtime:
        if not 1 <= args.vllm_port <= 65535:
            parser.error('Invalid vLLM server port.')
        if args.model != 'qwen17' or args.batch or args.checkpoint or args.chunk_seconds is not None:
            parser.error('--vllm-port uses the Qwen 1.7B server and its configured checkpoint.')
        try:
            from .vllm_realtime import VllmRealtime
        except ImportError:
            parser.exit(1, 'Install the local vLLM client dependency with pip install "websockets>=15,<17"\n')

        engine = VllmRealtime(args.vllm_port)
    elif service_asr is not None:
        if not 1 <= service_asr <= 65535 or args.model not in ('qwen17', 'whisper-turbo'):
            parser.error('Invalid resident ASR configuration.')
        from .asr_service import ResidentASR

        engine = ResidentASR(service_asr, args.model)
    elif args.model == 'whisper-turbo':
        if args.chunk_seconds is not None:
            parser.error('--chunk-seconds is for Qwen and Fun-ASR models')
        try:
            from .whisper import WhisperTranscriber
            engine = WhisperTranscriber(args.checkpoint, args.device)
        except ModuleNotFoundError:
            parser.exit(1, 'Install Whisper dependencies with pip install -r requirements-whisper.txt\n')
    else:
        from .native import Transcriber
        engine = Transcriber(args.model, args.checkpoint, args.device, args.chunk_seconds)

    def transcribe(path, track=0, context=args.context):
        from .media import decode_audio

        samples = decode_audio(path, track)
        chunks = engine.transcribe(samples)
        raw = '\n'.join(chunk['text'] for chunk in chunks)
        report = {'model': args.model, 'audio_track': track, 'duration_seconds': len(samples) / 16000,
                  'chunks': chunks, 'raw_text': raw}
        if args.correct:
            report['correction'] = correct(raw, context, args.correction_port)
        return report

    if args.command == 'file':
        report = transcribe(args.input, args.audio_track)
        if args.out:
            write_report(args.out, report)
        print(report.get('correction', {}).get('text', report['raw_text']))
        if report.get('correction', {}).get('rejected'):
            print('Some edits were rejected. See the JSON report for details.', file=sys.stderr)
    elif args.command == 'web':
        from .web import serve

        serve(transcribe, args.context, args.correct, args.port)
    else:
        from .dictation import run

        def emit(event, **details):
            print(json.dumps({'event': event, **details}, ensure_ascii=False), flush=True)

        streaming = args.model == 'whisper-turbo' and not args.batch
        if streaming and service_asr is None:
            print('Preparing Whisper preview...', file=sys.stderr, flush=True)
            engine.warm_up()

        def correct_text(text):
            if not args.correct:
                return text
            result = correct(text, args.context, args.correction_port)
            if result['rejected']:
                if args.json_events:
                    emit('warning', text='部分纠错建议未应用，保留了对应原文。')
                else:
                    print('Some correction proposals were rejected or unavailable.', file=sys.stderr)
            return result['text']

        try:
            run(engine, args.key, correct_text, stream=streaming or vllm_realtime,
                vllm_realtime=vllm_realtime, emit=emit if args.json_events else None)
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
