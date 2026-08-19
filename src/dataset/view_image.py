import matplotlib.pyplot as plt
import matplotlib.image as mpimg

img = mpimg.imread("data/raw/example_sdss.jpg")

plt.imshow(img)
plt.axis("off")
plt.title("SDSS Galaxy Image")
plt.show()
