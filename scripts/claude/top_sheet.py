import sys; from PIL import Image
n = sys.argv[1:]; S = Image.new('RGB', (7 * 480, 480 * len(n)))
for j, k in enumerate(n):
    for i in range(7): S.paste(Image.open(f'work/p/top_{k[:-1]}_{i}{k[-1]}.png').convert('RGB').resize((480, 480)), (i * 480, j * 480))
S.save('work/p/_x.png')
