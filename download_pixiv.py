import os
from getpass import getpass
import time
import requests
import re

# 配置
KEYWORD = "泽渡可可"  # 搜索日文名和中文名，中间用 OR 连接
SAVE_DIR = './dataset/target'
MAX_IMAGES = 200  # 下载图片数量上限

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
    'Referer': 'https://www.pixiv.net/',
}

def get_image_pages(illust_id, session):
    url = f'https://www.pixiv.net/ajax/illust/{illust_id}/pages'
    try:
        res = session.get(url, headers=HEADERS)
        if res.status_code == 200:
            data = res.json()
            if not data['error']:
                return [page['urls']['original'] for page in data['body']]
    except Exception as e:
        print(f"获取图片详情失败 {illust_id}: {e}")
    return []

def download_file(url, folder):
    filename = url.split('/')[-1]
    path = os.path.join(folder, filename)
    if os.path.exists(path):
        print(f"已存在: {filename}")
        return True
    
    try:
        print(f"下载中: {filename} ...")
        res = requests.get(url, headers=HEADERS, stream=True)
        if res.status_code == 200:
            with open(path, 'wb') as f:
                for chunk in res.iter_content(1024):
                    f.write(chunk)
            return True
    except Exception as e:
        print(f"下载失败 {url}: {e}")
    return False

def main():
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)
        print(f"创建目录: {SAVE_DIR}")

    # 获取 PHPSESSID
    phpsessid = os.getenv('PIXIV_PHPSESSID', '').strip()
    if not phpsessid:
        print("需要 PHPSESSID 才能下载 Pixiv 图片。")
        print("获取方法: 登录 Pixiv -> F12 打开开发者工具 -> Application (应用) -> Cookies -> 复制 PHPSESSID 的值")
        phpsessid = getpass("请输入你的 PHPSESSID: ").strip()
    
    if not phpsessid:
        print("未提供 PHPSESSID，无法进行。")
        return

    session = requests.Session()
    session.cookies.update({'PHPSESSID': phpsessid})
    session.headers.update(HEADERS)

    count = 0
    page = 1
    
    print(f"开始搜索关键词: {KEYWORD}")

    while count < MAX_IMAGES:
        search_url = f'https://www.pixiv.net/ajax/search/artworks/{KEYWORD}'
        params = {
            'word': KEYWORD,
            'order': 'popular_d', # 按热度排序 (需要高级会员) -> 如果不是会员会自动由于权限不足这里可能不起效，或者回退到 date_d。
            # 普通用户建议 'date_d' (最新) 或不传默认。我们会尝试 popular_d，如果pixiv忽略则无妨。
            # 为了保证有结果，普通用户可以用 'popular_d' (实际上API对于非会员可能也就是返回普通的) 
            # 稳妥起见我们用 'date_d' 或者不传 order 参数让它默认。
            # Pixiv 网页版默认是 'date_d' (按投稿时间)。
            # 我们这里使用 'date_d' 保证非会员可用。
            'order': 'date_d',
            'mode': 'safe',
            'p': page,
            's_mode': 's_tag', # 标签部分匹配 (s_tag) 比完全匹配 (s_tag_full) 能搜到更多
            'type': 'illust_and_ugoira',
            'lang': 'zh'
        }

        try:
            print(f"正在获取第 {page} 页...")
            res = session.get(search_url, params=params)
            if res.status_code != 200:
                print(f"搜索API请求失败: {res.status_code}")
                break
            
            data = res.json()
            if data['error']:
                print(f"API返回错误: {data['message']}")
                break
            
            illusts = data['body']['illustManga']['data']
            if not illusts:
                print("未找到更多图片。")
                break

            for illust in illusts:
                if count >= MAX_IMAGES:
                    break
                
                # 跳过广告或无效数据
                if 'id' not in illust: 
                    continue

                illust_id = illust['id']
                # 获取原图链接
                image_urls = get_image_pages(illust_id, session)
                
                for img_url in image_urls:
                    if count >= MAX_IMAGES:
                        break
                    
                    if download_file(img_url, SAVE_DIR):
                        count += 1
                        #time.sleep(1) # 礼貌延时
                
            page += 1
            time.sleep(2) # 翻页延时

        except Exception as e:
            print(f"发生异常: {e}")
            break

    print(f"下载完成，共下载 {count} 张图片至 {SAVE_DIR}")

if __name__ == '__main__':
    main()
