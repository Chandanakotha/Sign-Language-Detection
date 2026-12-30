# Sign Language Detection

A desktop app that turns American Sign Language (ASL) finger spelling into text and speech, live from a webcam.

![The app reading a hand sign and building a sentence](demoimage.png)

## What it does

- Reads the letters **A to Z** from your hand
- Builds words and sentences, and suggests spellings
- Reads the text aloud
- Saves or copies the result
- Has a dark mode and quick phrases

**Accuracy:** 95% in my own testing.

## How it works

1. **Find the hand.** MediaPipe marks 21 points on the hand in each camera frame.
2. **Draw a skeleton.** The points are drawn as lines on a plain white image. This reduces the effect of the background, skin tone and lighting.
3. **Classify.** A CNN sorts the skeleton into one of 8 groups of similar-looking letters.
4. **Pick the letter.** Rules based on the distances and positions of the points choose the exact letter in that group.

| Group | Letters |
| :-: | --- |
| 0 | A, E, M, N, S, T |
| 1 | B, D, F, I, K, R, U, V, W |
| 2 | C, O |
| 3 | G, H |
| 4 | L |
| 5 | P, Q, Z |
| 6 | X |
| 7 | J, Y |

**Why 8 groups?** Letters such as M, N and S look almost the same as skeletons. Grouping them gives the CNN an easier task, and the rules then settle the small differences.

## Built with

Python, TensorFlow/Keras, MediaPipe, OpenCV, Tkinter, pyttsx3 (speech) and PyEnchant (spelling)

## Run it

You need Python 3.9 or newer and a webcam.

```bash
git clone https://github.com/Chandanakotha/Sign-Language-Detection.git
cd Sign-Language-Detection
pip install -r requirements.txt
python final_pred.py
```

`tensorflow-macos` in `requirements.txt` is only for Mac. On Windows or Linux, remove that line first.

Hold each sign still for about half a second. A thumbs up adds a space, and a thumbs down deletes the last letter.

## Files

| File | Purpose |
| --- | --- |
| `final_pred.py` | The app: camera, prediction and window |
| `my_hand_tracker.py` | Hand tracking with MediaPipe |
| `cnn8grps_rad1_model.h5` | The trained CNN |
| `hand_landmarker.task` | MediaPipe's hand model |

## Limits

- It works best with good light and a plain background.
- It reads one frame at a time. J and Z are signed with movement, so they are recognised by hand shape only.
- It reads single letters, not full-word signs.

## Next steps

- Test with more people and publish the results for each letter
- Read movement across frames
- Make a web or mobile version

## Author

**Chandana Kotha** | [Portfolio](https://chandanakotha.vercel.app)
