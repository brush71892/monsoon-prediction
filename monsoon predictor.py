import sys
import zipfile
import numpy as np
import pandas as pd
import pygame
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

print("loading model and data")

model = load_model("test-model_100.keras")

with zipfile.ZipFile("archive.zip") as z:
    df = pd.read_csv(z.open("Asian_Monsoon_Flood_Risk_Index.csv"), sep=",")

df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

print("making sliders")

feature_cols = [
    "region_id",
    "topographic_wetness_index",
    "river_discharge_rate_cms",
    "deforestation_rate_pct",
    "urban_impervious_pct",
    "soil_moisture_anomaly",
    "flood_probability",
    "flood_target_binary",
]

region_names = { 0: "Chao Phraya (TH)", 1: "Red River (VN)", 2: "Mekong Delta (VN)", 3: "Indus Plain (PK)", 4: "Ayeyarwady (MM)", 5: "Ganges-Brahmaputra (BD)"}

df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

place_map = {
    "Chao_Phraya_TH": 0,
    "Red_River_VN": 1,
    "Mekong_Delta_VN": 2,
    "Indus_Plain_PK": 3,
    "Ayeyarwady_MM": 4,
    "Ganges_Brahmaputra_BD": 5,
}

edf = df["region_id"]
df["region_id"] = df["region_id"].map(place_map)

scaler = StandardScaler()
scaler.fit(df[feature_cols])

df["region_id"] = edf

sliders_config = [
    {"name": "Region ID", "min": 0, "max": 5, "val": 0, "int_slider": True},
    {
        "name": "Topographic Wetness",
        "min": float(df["topographic_wetness_index"].min()),
        "max": float(df["topographic_wetness_index"].max()),
        "val": float(df["topographic_wetness_index"].mean()),
    },
    {
        "name": "River Discharge (cms)",
        "min": float(df["river_discharge_rate_cms"].min()),
        "max": float(df["river_discharge_rate_cms"].max()),
        "val": float(df["river_discharge_rate_cms"].mean()),
    },
    {
        "name": "Deforestation Rate (%)",
        "min": float(df["deforestation_rate_pct"].min()),
        "max": float(df["deforestation_rate_pct"].max()),
        "val": float(df["deforestation_rate_pct"].mean()),
    },
    {
        "name": "Urban Impervious (%)",
        "min": float(df["urban_impervious_pct"].min()),
        "max": float(df["urban_impervious_pct"].max()),
        "val": float(df["urban_impervious_pct"].mean()),
    },
    {
        "name": "Soil Moisture Anomaly",
        "min": float(df["soil_moisture_anomaly"].min()),
        "max": float(df["soil_moisture_anomaly"].max()),
        "val": float(df["soil_moisture_anomaly"].mean()),
    },
    {
        "name": "Flood Probability",
        "min": float(df["flood_probability"].min()),
        "max": float(df["flood_probability"].max()),
        "val": float(df["flood_probability"].mean()),
    },
    {
        "name": "Flood Target Binary",
        "min": float(df["flood_target_binary"].min()),
        "max": float(df["flood_target_binary"].max()),
        "val": float(df["flood_target_binary"].mean()),
    },
]

pygame.init()
WIDTH, HEIGHT = 800, 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("predict monsoon intensity")

bg = (240, 243, 246)
text_color = (30, 41, 59)
primary_color = (37, 99, 235)
slider_bg = (203, 213, 225)
button_hover = (29, 78, 216)
empty = (255, 255, 255)

font = pygame.font.SysFont("Arial", 16)
title_font = pygame.font.SysFont("Arial", 22, bold=True)

class Slider:
    def __init__(
        self, x, y, w, min_val, max_val, curr_val, label, int_slider=False
    ):
        self.rect = pygame.Rect(x, y, w, 10)
        self.min_val = min_val
        self.max_val = max_val
        self.val = curr_val
        self.label = label
        self.dragging = False
        self.int_slider = int_slider

        rel_pos = (self.val - self.min_val) / (
            self.max_val - self.min_val if self.max_val != self.min_val else 1
        )
        self.handle_rect = pygame.Rect(x + rel_pos * w - 8, y - 5, 16, 20)

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.handle_rect.collidepoint(
                event.pos
            ) or self.rect.collidepoint(event.pos):
                self.dragging = True
                self.update_val(event.pos[0])
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.update_val(event.pos[0])

    def update_val(self, mouse_x):
        mouse_x = max(self.rect.left, min(mouse_x, self.rect.right))
        rel_pos = (mouse_x - self.rect.left) / self.rect.width
        raw_val = self.min_val + rel_pos * (self.max_val - self.min_val)

        if self.int_slider:
            self.val = int(round(raw_val))

            snap_rel = (self.val - self.min_val) / (
                self.max_val - self.min_val
                if self.max_val != self.min_val
                else 1
            )
            self.handle_rect.centerx = self.rect.left + snap_rel * self.rect.width
        else:
            self.val = raw_val
            self.handle_rect.centerx = mouse_x

    def draw(self, surface):
        val_str = f"{int(self.val)}" if self.int_slider else f"{self.val:.2f}"
        lbl_text = font.render(f"{self.label}: {val_str}", True, text_color)
        surface.blit(lbl_text, (self.rect.left, self.rect.top - 22))

        pygame.draw.rect(surface, slider_bg, self.rect, border_radius=5)
        pygame.draw.rect(
            surface, primary_color, self.handle_rect, border_radius=4
        )
        
ui_sliders = []
start_y = 60
for cfg in sliders_config:
    ui_sliders.append(
        Slider(
            50,
            start_y,
            400,
            cfg["min"],
            cfg["max"],
            cfg["val"],
            cfg["name"],
            int_slider=cfg.get("int_slider", False),  
        )
    )
    start_y += 60
btn_rect = pygame.Rect(50, start_y, 200, 45)
prediction_result = None


def run_prediction():
    inputs = [s.val for s in ui_sliders]
    sample_df = pd.DataFrame([inputs], columns=feature_cols)
    scaled_sample = scaler.transform(sample_df)
    pred = model.predict(scaled_sample, verbose=0)
    return pred[0][0]


running = True
clock = pygame.time.Clock()

print("started")

while running:
    mouse_pos = pygame.mouse.get_pos()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        for slider in ui_sliders:
            slider.handle_event(event)

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if btn_rect.collidepoint(event.pos):
                prediction_result = run_prediction()

    screen.fill(bg)

    title_text = title_font.render(
        "predictor", True, text_color
    )
    screen.blit(title_text, (50, 15))

    for slider in ui_sliders:
        slider.draw(screen)

    btn_color = button_hover if btn_rect.collidepoint(mouse_pos) else primary_color
    pygame.draw.rect(screen, btn_color, btn_rect, border_radius=8)
    btn_text = font.render("predict intensity", True, (255,255,255))
    screen.blit(
        btn_text,
        (
            btn_rect.x + (btn_rect.width - btn_text.get_width()) // 2,
            btn_rect.y + (btn_rect.height - btn_text.get_height()) // 2,
        ),
    )

    if prediction_result is not None:
        res_text = title_font.render(
            f"predicted intensity: {prediction_result:.4f}",
            True,
            primary_color,
        )
        screen.blit(res_text, (270, start_y + 10))


    legend_x = 480
    legend_y = 60
    
    legend_title = title_font.render("region ids", True, text_color)
    screen.blit(legend_title, (legend_x, legend_y))
    
    y = legend_y + 40
    for region_id, name in region_names.items():
        text = font.render(f"{region_id} : {name}", True, text_color)
        screen.blit(text, (legend_x, y))
        y += 30

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
sys.exit()