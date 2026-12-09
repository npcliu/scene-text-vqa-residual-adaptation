"""CRC-checked selective ZIP/ZIP64 reads from the official HTTP range source."""
from collections import OrderedDict
import io
import os
from pathlib import Path
import re
import struct
import time
import threading
import zipfile
import zlib

import requests


class HTTPRangeReader(io.RawIOBase):
    def __init__(self, url, block_size=4 * 1024**2, max_blocks=8):
        self.url = url
        self.session = requests.Session()
        self.thread_local = threading.local()
        self.counter_lock = threading.Lock()
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.position = 0
        self.blocks = OrderedDict()
        self.transferred_bytes = 0
        self.requests_count = 0
        response = self.session.get(url, headers={'Range': 'bytes=-65536', 'Accept-Encoding': 'identity'},
                                    stream=True, timeout=(15, 45))
        if response.status_code != 206:
            response.close()
            raise RuntimeError(f'Range source rejected: HTTP {response.status_code}')
        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
        if not match:
            response.close()
            raise RuntimeError('Missing valid Content-Range')
        self.size = int(match[3])
        self.etag = response.headers.get('ETag')
        self.last_modified = response.headers.get('Last-Modified')
        tail = response.content
        response.close()
        self.transferred_bytes += len(tail)
        self.requests_count += 1
        self.tail_start = int(match[1])
        self.tail = tail

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if position < 0:
            raise ValueError('Negative seek')
        self.position = position
        return position

    def _range(self, start, end):
        if start >= self.tail_start:
            return self.tail[start - self.tail_start:end - self.tail_start + 1]
        for attempt in range(5):
            try:
                headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
                if self.etag:
                    headers['If-Range'] = self.etag
                if not hasattr(self.thread_local, 'session'):
                    self.thread_local.session = requests.Session()
                response = self.thread_local.session.get(self.url, headers=headers, stream=True, timeout=(15, 45))
                try:
                    expected = f'bytes {start}-{end}/{self.size}'
                    if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                        raise RuntimeError(f'Unexpected range response: {response.status_code}, {response.headers.get("Content-Range")} (wanted {expected})')
                    value = response.content
                    if len(value) != end - start + 1:
                        raise RuntimeError('Incomplete HTTP range')
                    with self.counter_lock:
                        self.transferred_bytes += len(value)
                        self.requests_count += 1
                    return value
                finally:
                    response.close()
            except (requests.RequestException, RuntimeError):
                if attempt == 4:
                    raise
                time.sleep(2 ** (attempt + 1))

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        parts = []
        while size > 0:
            if self.position >= self.tail_start:
                count = min(size, self.size - self.position)
                value = self.tail[self.position - self.tail_start:self.position - self.tail_start + count]
            else:
                block = self.position // self.block_size
                if block not in self.blocks:
                    start = block * self.block_size
                    self.blocks[block] = self._range(start, min(start + self.block_size, self.size) - 1)
                    while len(self.blocks) > self.max_blocks:
                        self.blocks.popitem(last=False)
                self.blocks.move_to_end(block)
                offset = self.position % self.block_size
                count = min(size, len(self.blocks[block]) - offset)
                value = self.blocks[block][offset:offset + count]
            if not value:
                break
            parts.append(value)
            self.position += len(value)
            size -= len(value)
        return b''.join(parts)

    def metadata(self):
        return {'url': self.url, 'archive_bytes': self.size, 'etag': self.etag,
                'last_modified': self.last_modified, 'range_requests': self.requests_count,
                'transferred_bytes': self.transferred_bytes}


class OfficialZip:
    def __init__(self, url):
        self.reader = HTTPRangeReader(url)
        self.zip = zipfile.ZipFile(self.reader)

    def extract_member(self, name, destination):
        destination = Path(destination)
        info = self.zip.getinfo(name)
        if destination.exists() and destination.stat().st_size == info.file_size:
            crc = 0
            with destination.open('rb') as stream:
                for block in iter(lambda: stream.read(4 * 1024**2), b''):
                    crc = zlib.crc32(block, crc)
            if crc == info.CRC:
                return {'member': name, 'bytes': info.file_size, 'crc32': f'{info.CRC:08x}', 'reused': True}
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + '.partial')
        if info.file_size < 8 * 1024**2 and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            # One exact request per selected image, without fetching megabytes
            # of unrelated neighboring members from a full-archive block cache.
            start = info.header_offset
            end = min(self.reader.size - 1, start + 30 + len(info.filename.encode('utf-8')) + info.compress_size + 1024)
            raw = self.reader._range(start, end)
            fields = struct.unpack('<IHHHHHIIIHH', raw[:30])
            if fields[0] != 0x04034b50 or fields[3] != info.compress_type or fields[2] & 1:
                raise RuntimeError('Unexpected or encrypted ZIP local header')
            offset = 30 + fields[-2] + fields[-1]
            if offset + info.compress_size > len(raw):
                raw = self.reader._range(start, start + offset + info.compress_size - 1)
            compressed = raw[offset:offset + info.compress_size]
            value = zlib.decompress(compressed, -15) if info.compress_type == zipfile.ZIP_DEFLATED else compressed
            if len(value) != info.file_size or zlib.crc32(value) != info.CRC:
                raise RuntimeError('Selected ZIP member CRC/length mismatch')
            with temporary.open('wb') as output:
                output.write(value)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, destination)
            return {'member': name, 'bytes': info.file_size, 'crc32': f'{info.CRC:08x}', 'reused': False}
        with self.zip.open(name) as source, temporary.open('wb') as output:
            while True:
                block = source.read(4 * 1024**2)
                if not block:
                    break
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        if temporary.stat().st_size != info.file_size:
            raise RuntimeError('Extracted member length mismatch')
        os.replace(temporary, destination)
        return {'member': name, 'bytes': info.file_size, 'crc32': f'{info.CRC:08x}', 'reused': False}
