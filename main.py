import streamlit as st
from PIL import Image
import io
import torch
from pydantic.experimental.pipeline import transform
from torchvision import transforms
import torch.nn as nn

class_names = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']


class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()

    self.first = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16 * 14 * 14, 64),
        nn.ReLU(),
        nn.Linear(64, 10)
    )

  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x


  transform = transforms.Compose([
      transforms.Grayscale(num_output_channels=1),
      transforms.Resize((28, 28)),
      transforms.ToTensor()
  ])


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CheckImage()
model.load_state_dict(torch.load('model_flow.pth', map_location=device))
model.to(device)
model.eval()


st.title('Flowers🌹')
st.text('Загрузите изоброжение и попробуйте угадать😁')

flowers_image = st.file_uploader('Загрузите изображение', type=['png', 'jpg', 'jpeg'])

if flowers_image:
    img = Image.open(flowers_image)
    st.image(img, caption='Загруженное изоброжение')

    if st.button('Определить Изоброжение😑'):
        try:
            img_tensor = transform(img).to(device)
            with torch.no_grad():
                pred = model(img_tensor)
                result = pred.argmax(dim=1).item()
                st.success(f'Модель думает, что это {class_names[result]}')
        except Exception as e:
            st.exception(f'Error {str(e)}')
    else:
        st.warning('Загрузите изображение')


