"""Losslessly shard a local safetensors checkpoint using bounded streaming I/O."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct

BLOCK = 1024 * 1024
LIMIT = 512 * BLOCK


def make_header(tensors, metadata):
    header = {'__metadata__': metadata} if metadata else {}
    offset = 0
    for name, info in tensors:
        size = info['data_offsets'][1] - info['data_offsets'][0]
        header[name] = {'dtype': info['dtype'], 'shape': info['shape'],
                        'data_offsets': [offset, offset + size]}
        offset += size
    raw = json.dumps(header, separators=(',', ':')).encode('utf-8')
    raw += b' ' * (-len(raw) % 8)
    return raw, offset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--source-sha256', required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.out.resolve()
    if source.parent == out:
        raise ValueError('Derived output must be separate from the source directory')
    with source.open('rb') as stream:
        prefix = stream.read(8)
        raw_header = stream.read(struct.unpack('<Q', prefix)[0])
    original = json.loads(raw_header)
    tensors = sorted(((k, v) for k, v in original.items() if k != '__metadata__'),
                     key=lambda item: item[1]['data_offsets'][0])
    cursor = 0
    for name, info in tensors:
        start, end = info['data_offsets']
        if start != cursor or end < start:
            raise ValueError(f'Noncontiguous tensor payload: {name}')
        cursor = end
    if source.stat().st_size != 8 + len(raw_header) + cursor:
        raise ValueError('Source length does not match tensor offsets')
    metadata = original.get('__metadata__', {})
    groups = []
    group = []
    for item in tensors:
        candidate = group + [item]
        header, size = make_header(candidate, metadata)
        if group and size + len(header) + 8 > LIMIT:
            groups.append(group)
            group = [item]
        else:
            group = candidate
    if group:
        groups.append(group)
    out.mkdir(parents=True, exist_ok=False)
    source_hash = hashlib.sha256(prefix + raw_header)
    weight_map = {}
    shard_records = []
    tensor_records = []
    with source.open('rb') as input_stream:
        input_stream.seek(8 + len(raw_header))
        for index, group in enumerate(groups, 1):
            name = f'model-{index:05d}-of-{len(groups):05d}.safetensors'
            temporary = out / ('.' + name + '.tmp')
            header, size = make_header(group, metadata)
            hashes = []
            with temporary.open('xb') as target:
                target.write(struct.pack('<Q', len(header)))
                target.write(header)
                for key, info in group:
                    remaining = info['data_offsets'][1] - info['data_offsets'][0]
                    tensor_hash = hashlib.sha256()
                    while remaining:
                        block = input_stream.read(min(BLOCK, remaining))
                        if not block:
                            raise EOFError(key)
                        target.write(block)
                        source_hash.update(block)
                        tensor_hash.update(block)
                        remaining -= len(block)
                    hashes.append(tensor_hash.hexdigest())
                    weight_map[key] = name
            # Re-read the generated payload and verify every tensor independently.
            shard_hash = hashlib.sha256()
            with temporary.open('rb') as target:
                derived_prefix = target.read(8)
                derived_header = target.read(struct.unpack('<Q', derived_prefix)[0])
                shard_hash.update(derived_prefix + derived_header)
                for (key, info), expected in zip(group, hashes):
                    remaining = info['data_offsets'][1] - info['data_offsets'][0]
                    tensor_hash = hashlib.sha256()
                    while remaining:
                        block = target.read(min(BLOCK, remaining))
                        if not block:
                            raise EOFError(key)
                        shard_hash.update(block)
                        tensor_hash.update(block)
                        remaining -= len(block)
                    if tensor_hash.hexdigest() != expected:
                        raise ValueError(f'Derived tensor differs: {key}')
                    tensor_records.append({'name': key, 'sha256': expected, 'shard': name})
                if target.read(1):
                    raise ValueError(f'Unexpected trailing bytes: {name}')
            if temporary.stat().st_size != 8 + len(header) + size:
                raise ValueError(name)
            temporary.rename(out / name)
            shard_records.append({'file': name, 'size': (out / name).stat().st_size,
                                  'sha256': shard_hash.hexdigest(),
                                  'exceeds_512_mib_single_tensor': size + len(header) + 8 > LIMIT})
            print(f'Verified shard {index}/{len(groups)}: {name}, {size / BLOCK:.1f} MiB payload', flush=True)
    if source_hash.hexdigest() != args.source_sha256:
        raise ValueError('Original checkpoint SHA256 differs from the official value')
    for path in source.parent.iterdir():
        if path.is_file() and path.suffix in ('.json', '.jinja', '.txt') and path.name != 'download-manifest.json':
            shutil.copyfile(path, out / path.name)
    index = {'metadata': {'total_size': cursor}, 'weight_map': weight_map}
    (out / 'model.safetensors.index.json').write_text(json.dumps(index, indent=2), encoding='utf-8')
    manifest = {
        'status': 'verified_lossless_derived_shards',
        'source': str(source), 'source_official_sha256': args.source_sha256,
        'source_actual_sha256': source_hash.hexdigest(), 'tensor_count': len(tensors),
        'total_tensor_payload_bytes': cursor, 'target_shard_bytes': LIMIT,
        'note': 'An indivisible tensor larger than512MiB occupies its own shard.',
        'shards': shard_records, 'tensors': tensor_records,
    }
    (out / 'derived-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'VERIFIED {len(tensors)} tensors, {len(groups)} shards: {out}', flush=True)


if __name__ == '__main__':
    main()
