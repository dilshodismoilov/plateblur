import io
import json

import numpy as np
from PIL import Image

from collector import Collection, Robots, extract_candidates, quality, plausible_plate


def test_olx_extracts_car_gallery_without_recommendations():
    ad = dict(id=42, url='/d/obyavlenie/car-ID42.html', photos=[
        'https://frankfurt.apollo.olxcdn.com/v1/files/car/image;s=1000x750',
        'https://frankfurt.apollo.olxcdn.com/v1/files/car/image;s=750x500'])
    state = {'listing': {'listing': {'ads': [ad]}}, 'recommendations': {'photos': ['unrelated']}}
    html = 'window.__PRERENDERED_STATE__ = ' + json.dumps(json.dumps(state)) + ';'
    rows = extract_candidates('olx', html)
    assert len(rows) == 1
    assert rows[0]['listing_id'] == '42'
    assert rows[0]['listing_url'].startswith('https://www.olx.uz/d/')


def test_avto_gallery_and_lazy_images():
    html = '''<img src="https://example.com/logo.jpg"><div class="a-elem" data-id="123">
    <img src="https://kluz-photos.kcdn.online/webp/ab/uuid/1-160x120.webp">
    <img src="" data-url="https://kluz-photos.kcdn.online/webp/ab/uuid/2-160x120.webp"></div>'''
    rows = extract_candidates('avtoelon', html)
    assert len(rows) == 2
    assert all(r['image_url'].endswith('-full.webp') for r in rows)
    assert rows[1]['listing_url'] == 'https://avtoelon.uz/a/show/123'


def test_robots_wildcard_allow_override():
    robots = Robots('User-agent: *\nDisallow: /*?*\nAllow: /*/?page=\nDisallow: /my$')
    assert robots.allows('https://avtoelon.uz/avto/?page=2')
    assert not robots.allows('https://avtoelon.uz/avto/?tracking=yes')
    assert not robots.allows('https://avtoelon.uz/my')
    assert robots.allows('https://avtoelon.uz/myother')


def test_quality_rejects_tiny_and_blurry():
    assert quality(Image.new('RGB',(120,100)))[0] == 'tiny_image'
    assert quality(Image.new('RGB',(800,600)))[0] == 'blurry_image'


class AcceptVision:
    def check(self, image):
        return 'accepted', {'plate_box':[10,10,100,30]}


def test_visibility_allows_ocr_digit_confusion_but_rejects_placeholders():
    assert plausible_plate('O1A123BC',.8)
    assert plausible_plate('7OU123BC',.9)
    assert not plausible_plate('LYNKCO10',.99)
    assert not plausible_plate('NEXIA3',.99)
    assert not plausible_plate('S0T1LAD1',.99)
    assert not plausible_plate('01123',.99)
    assert not plausible_plate('01A123BC',.4)


def test_logging_duplicates_failures_and_resume(tmp_path):
    coll=Collection(tmp_path)
    candidates=[dict(source='olx',listing_id=str(i),listing_url=f'https://example.com/ad/{i}',
                     image_url=f'https://example.com/{i}.jpg') for i in range(5)]
    coll.add_page('olx',1,'https://example.com',candidates)
    rows=list(coll.db.execute('SELECT * FROM images ORDER BY listing_id'))
    img=Image.fromarray(np.random.default_rng(12).integers(0,256,(600,800,3),dtype=np.uint8))
    buf=io.BytesIO();img.save(buf,format='JPEG',quality=95);payload=buf.getvalue()
    coll.process(rows[0],payload,None,AcceptVision())
    coll.process(rows[1],payload,None,AcceptVision())
    coll.process(rows[2],None,'Timeout',AcceptVision())
    coll.process(rows[3],b'not an image',None,AcceptVision())
    # Identical decoded pixels in a different file encoding must be a near duplicate.
    buf=io.BytesIO();Image.open(io.BytesIO(payload)).save(buf,format='PNG')
    coll.process(rows[4],buf.getvalue(),None,AcceptVision())
    report=coll.report(1500)
    assert report['photos_downloaded_before'] == 4
    assert report['photos_kept_after'] == 1
    assert report['photos_removed'] == 3
    assert report['download_failures'] == 1
    assert report['removal_reasons'] == {'exact_duplicate':1,'corrupt_image':1,'near_duplicate':1}
    assert len(list((tmp_path/'data/raw').glob('*.jpg'))) == 1
    coll.db.close()
    resumed=Collection(tmp_path)
    resumed.add_page('olx',1,'https://example.com',candidates)
    assert resumed.report(1500)['unique_discovered'] == 5
    assert len(resumed.hashes) == 1
