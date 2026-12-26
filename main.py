import os
import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

MODEL_PATH = "mnist_cnn.pth"
CANVAS_SIZE = 280
BRUSH_RADIUS = 10

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        return self.fc_layers(x)

def get_or_train_model(device):
    model = DigitCNN().to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
        model.eval()
        return model

    print("Training model for the first time...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(3):
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch + 1}/3 - Loss: {running_loss / len(train_loader):.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    model.eval()
    return model

class DigitApp:
    def __init__(self, root, model, device):
        self.root = root
        self.model = model
        self.device = device
        self.root.title("MNIST Digit Recognizer")
        self.root.resizable(False, False)

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black", cursor="cross")
        self.canvas.grid(row=0, column=0, columnspan=2, padx=12, pady=12)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)

        self.result_label = tk.Label(root, text="Draw a digit (0-9)", font=("Helvetica", 16, "bold"))
        self.result_label.grid(row=1, column=0, columnspan=2, pady=(0, 8))

        self.predict_btn = tk.Button(root, text="Predict", width=12, font=("Helvetica", 11), command=self.predict)
        self.predict_btn.grid(row=2, column=0, padx=12, pady=(0, 12), sticky="e")

        self.clear_btn = tk.Button(root, text="Clear", width=12, font=("Helvetica", 11), command=self.clear)
        self.clear_btn.grid(row=2, column=1, padx=12, pady=(0, 12), sticky="w")

        self.transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

    def paint(self, event):
        x1, y1 = event.x - BRUSH_RADIUS, event.y - BRUSH_RADIUS
        x2, y2 = event.x + BRUSH_RADIUS, event.y + BRUSH_RADIUS
        self.canvas.create_oval(x1, y1, x2, y2, fill="white", outline="white")
        self.draw.ellipse([x1, y1, x2, y2], fill=255)

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="Draw a digit (0-9)")

    def preprocess(self):
        bbox = self.image.getbbox()
        if not bbox:
            return None
        cropped = self.image.crop(bbox)
        padded = ImageOps.pad(cropped, (max(cropped.size), max(cropped.size)), color=0)
        padded = ImageOps.expand(padded, border=int(max(cropped.size) * 0.25), fill=0)
        tensor = self.transform(padded).unsqueeze(0).to(self.device)
        return tensor

    def predict(self):
        tensor = self.preprocess()
        if tensor is None:
            self.result_label.config(text="Canvas is empty")
            return
        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        self.result_label.config(text=f"Prediction: {predicted.item()} ({confidence.item() * 100:.1f}%)")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_or_train_model(device)
    root = tk.Tk()
    app = DigitApp(root, model, device)
    root.mainloop()