"""찍은 그림을 한 장으로 붙인다: tile.py 출력 칸수 입력들"""
import sys; from PIL import Image
L = [Image.open(x).convert('RGBA') for x in sys.argv[3:]]; n = int(sys.argv[2]); w, h = L[0].size; o = Image.new('RGB', (w * n, h * -(-len(L) // n)), (205, 203, 210)); [o.paste(x, (w * (i % n), h * (i // n)), x) for i, x in enumerate(L)]; o.save(sys.argv[1])
