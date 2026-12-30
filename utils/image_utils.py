import urllib.parse
from io import BytesIO

import requests
from PIL import Image, UnidentifiedImageError

USER_AGENT = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
              'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36')
REQUEST_TIMEOUT = 15
MAX_IMAGE_BYTES = 20 * 1024 * 1024  # a hostile URL must not be able to exhaust memory
CHUNK_BYTES = 64 * 1024


def search_pexels(search_term, api_key):
    """Return an image URL for the search term via the Pexels API, or None."""
    if not api_key:
        return None
    try:
        url = ('https://api.pexels.com/v1/search?query='
               f'{urllib.parse.quote(search_term)}&per_page=1')
        response = requests.get(
            url,
            headers={'User-Agent': USER_AGENT, 'Authorization': api_key},
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code == 200:
            photos = response.json().get('photos', [])
            if photos:
                return photos[0]['src']['medium']
    except requests.RequestException:
        pass
    return None


def get_placeholder_url(search_term):
    """A deterministic placeholder URL (picsum seed; not random, not term-relevant)."""
    seed = urllib.parse.quote(search_term)
    return f'https://picsum.photos/seed/{seed}/400/400'


def find_image_url(search_term, pexels_api_key=None):
    """Find an image URL for a search term, falling back to a placeholder."""
    url = search_pexels(search_term, pexels_api_key)
    return url if url else get_placeholder_url(search_term)


def load_image_from_url(url):
    """Download an image and return it as an RGB PIL Image.

    Only http(s) URLs are fetched. The response must be an image/* type and at most
    MAX_IMAGE_BYTES; the size is checked from Content-Length and again while streaming, so
    a missing or lying header cannot get around the cap.
    """
    if urllib.parse.urlsplit(url).scheme.lower() not in ('http', 'https'):
        raise ValueError('Image URLs must start with http:// or https://.')
    headers = {
        'User-Agent': USER_AGENT,
        'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8',
    }
    with requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT, stream=True) as response:
        response.raise_for_status()

        content_type = response.headers.get('Content-Type', '')
        if content_type and not content_type.startswith('image/'):
            raise ValueError(f'URL returned non-image content: {content_type}')

        declared = response.headers.get('Content-Length')
        if declared is not None:
            try:
                declared_bytes = int(declared)
            except (TypeError, ValueError):
                declared_bytes = None
            if declared_bytes is not None and declared_bytes > MAX_IMAGE_BYTES:
                raise ValueError(
                    f'Image is larger than the {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.')

        data = bytearray()
        for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
            if not chunk:
                continue
            data.extend(chunk)
            if len(data) > MAX_IMAGE_BYTES:
                raise ValueError(
                    f'Image is larger than the {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.')

    if not data:
        raise ValueError('URL returned an empty response.')
    try:
        return Image.open(BytesIO(bytes(data))).convert('RGB')
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f'URL did not return a readable image: {exc}') from exc


def load_image_from_file(path):
    """Open a local image file as an RGB PIL Image."""
    return Image.open(path).convert('RGB')
