import cv2
import numpy as np

# --- CONFIGURAÇÕES AJUSTADAS ---
THRESHOLD_CANNY_1 = 50   # Sensibilidade do contorno (ajuste se sumir bordas)
THRESHOLD_CANNY_2 = 150  # Força do contorno
EXPOSURE = 1.3           # Brilho do preenchimento
ATTENUATION = 1.0        # Contraste do preenchimento
# -------------------------------

def carregar_luts():
    edges_lut = cv2.imread('edgesASCII.png', cv2.IMREAD_GRAYSCALE)
    fill_lut = cv2.imread('fillASCII.png', cv2.IMREAD_GRAYSCALE)
    if edges_lut is None or fill_lut is None:
        raise FileNotFoundError("Certifique-se de que edgesASCII.png e fillASCII.png estão na pasta.")
    return edges_lut, fill_lut

def processar_ascii(image_path):
    img = cv2.imread(image_path)
    if img is None: return print("Erro: Imagem não encontrada.")
    
    h, w, _ = img.shape
    # Ajusta para ser múltiplo de 8 e garante que a imagem não seja minúscula
    img = cv2.resize(img, (w - (w % 8), h - (h % 8)))
    h, w, _ = img.shape

    # 1. Luminância
    weights = np.array([0.0722, 0.7152, 0.2127]).reshape((1, 3))
    gray = cv2.transform(img, weights)
    
    # 2. Detecção de Bordas de Contorno (Canny)
    # O Canny é muito melhor que o DoG para "Outlines"
    edges = cv2.Canny(gray, THRESHOLD_CANNY_1, THRESHOLD_CANNY_2)
    # Dilatamos as bordas para o bloco 8x8 detectar melhor a presença de linha
    kernel = np.ones((3,3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # 3. Sobel para Direção (Ângulo)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    _, ang = cv2.cartToPolar(gx, gy)

    # Preparar saída
    output = np.zeros((h, w), dtype=np.uint8)
    edges_lut, fill_lut = carregar_luts()

    for y in range(0, h, 8):
        for x in range(0, w, 8):
            roi_edge = edges[y:y+8, x:x+8]
            roi_gray = gray[y:y+8, x:x+8]
            roi_ang = ang[y:y+8, x:x+8]

            # Só usa textura de borda se houver contorno detectado pelo Canny no bloco
            if np.any(roi_edge > 0):
                # Direção predominante baseada no Sobel
                angle = np.median(roi_ang) * 180 / np.pi
                idx = int((angle % 180) / 36)
                idx = min(idx, 4) # Segurança para não estourar a LUT de 40px
                char_tile = edges_lut[0:8, idx*8:(idx+1)*8]
            else:
                # Caso contrário, usa preenchimento normal por luz
                lum = np.mean(roi_gray) / 255.0
                lum = np.clip(pow(lum * EXPOSURE, ATTENUATION), 0, 0.99)
                idx_fill = int(lum * 10)
                idx_fill = min(idx_fill, 9) # Segurança para LUT de 80px
                char_tile = fill_lut[0:8, idx_fill*8:(idx_fill+1)*8]

            output[y:y+8, x:x+8] = char_tile
            
    cv2.imwrite("resultado_outline.png", output)
    cv2.imshow("Somente Bordas de Contorno", output)
    cv2.waitKey(0)

processar_ascii('generated-image-1778545241373.jpeg')