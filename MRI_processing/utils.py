"""
Αυτό το αρχείο παρέχει βοηθητικές συναρτήσεις για την 2η άσκηση του μαθήματος:
ΗΥ-371 ~ Ψηφιακή Επεξεργασία Εικόνων
Πανεπιστήμιο Κρήτης ~ Τμήμα Επιστήμης Υπολογιστών
Χειμερινό Εξάμηνο 2023-2024
By: Ιωάννης Καζιάλες - kaziales@csd.uoc.gr

Το αρχείο αυτό περιέχει τις παρακάτω συναρτήσεις/κλάσεις:
- show_distribution:    βοηθάει στη δημιουργία γραφήματος μιας κατανομής.
- antialias:            εφαρμόζει φίλτρο περιορισμού ψευδώνυμων συχνοτήτων σε μια εικόνα.
- normalize:            κάνει την κανονικοποίηση μιας εικόνας στο διάστημα [0, 1].
- ImageLoader:          φορτώνει εικόνες από ένα φάκελο.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def show_distribution(distribution, color='r', title=None, xlabel=None, ylabel=None, label=None, opacity=0.2):
    """
    Αυτή η συνάρτηση βοηθάει στη δημιουργία γραφήματος μιας κατανομής.
    Τρόπος χρήσης:
        plt.figure()
        show_distribution(distr, color='g', title='Μια κατανομή')
        plt.show()
    Παράμετροι:
        - distribution  (np.ndarray)   Ο πίνακας της κατανομής (διαστάσεις: 1x256)
        - color         (str)          Το χρώμα της κατανομής στο γράφημα.
        - title         (str)          Ο τίτλος του γραφήματος.
        - xlabel        (str)          Η ετικέτα του άξονα x.
        - ylabel        (str)          Η ετικέτα του άξονα y.
        - label         (str)          Η ετικέτα της κατανομής.
        - opacity       (float)        Η διαφάνεια της κατανομής.
    """
    x = np.arange(256)
    plt.fill_between(x, distribution, color=color, alpha=opacity)
    plt.plot(x, distribution, color=color, label=label)
    if title is not None:
        plt.title(title)
    if xlabel is not None:
        plt.xlabel(xlabel)
    if ylabel is not None:
        plt.ylabel(ylabel)

def antialias(image: np.ndarray) -> np.ndarray:
    """
    Αυτή η συνάρτηση εφαρμόζει φίλτρο περιορισμού ψευδώνυμων συχνοτήτων 
    σε μια εικόνα.
    Τρόπος χρήσης:
        antialiased_image = antialias(image)
    Παράμετροι:
        - image                 (np.ndarray)   Η εικόνα που θα εφαρμοστεί το φίλτρο.
    Επιστρέφει:
        - antialiased_image     (np.ndarray)   Η φιλτραρισμένη εικόνα.
    """
    filter_size = 11
    sigma = 1.67
    gaussian_kernel = cv2.getGaussianKernel(filter_size, sigma)
    kernel = np.outer(gaussian_kernel, gaussian_kernel)
    return cv2.filter2D(image, -1, kernel)


def normalize(image: np.ndarray) -> np.ndarray:
    """
    Αυτή η συνάρτηση κάνει την κανονικοποίηση μιας εικόνας στο διάστημα [0, 1].
    Τρόπος χρήσης:
        normalized_image = normalize(image)
    Παράμετροι:
        - image                 (np.ndarray)   Η εικόνα που θα κανονικοποιηθεί.
    Επιστρέφει:
        - normalized_image      (np.ndarray)   Η κανονικοποιημένη εικόνα.
    """
    #return cv2.normalize(image, None, 0, 1.0, cv2.NORM_, dtype=cv2.CV_32F)
    return image / 255.0


class ImageLoader:
    """
    Αυτή η κλάση χρησιμοποιείται για τη φόρτωση εικόνων από ένα φάκελο.
    Ενδεικτική Χρήση:
        images = ImageLoader(directory_path="path/to/folder", color=False)
        for path, image in images:
            if image is not None:
                cv2.imshow(path, image)

    ή, για να φορτώσετε μόνο μία εικόνα:
        images = ImageLoader(directory_path="path/to/folder", color=False)
        path, image = next(images)

    Παράμετροι:
        - directory_path    (str)   Η διαδρομή προς τον φάκελο που περιέχει τις εικόνες.
        - color             (bool)  Αν οι εικόνες είναι RGB ή ασπρόμαυρες (default: False -> grayscale)
    """
    def __init__(self, directory_path: str, color: bool = False) -> None:
        self.directory_path = directory_path
        self.is_rgb         = color
        self._get_image_files()

    def _get_image_files(self):
        image_files = []
        for filename in os.listdir(self.directory_path):
            if filename.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_files.append(os.path.join(self.directory_path, filename))
        image_files.sort()
        image_files.sort(key = len)
        self.image_files    = image_files
        self.image_count    = len(self.image_files)
        self.current_index  = 0

    def __len__(self):
        return self.image_count

    def __iter__(self):
        return self

    def __next__(self):
        if self.current_index < len(self.image_files):
            image_path = self.image_files[self.current_index]
            image = cv2.imread(image_path, cv2.IMREAD_COLOR if self.is_rgb else cv2.IMREAD_GRAYSCALE)
            self.current_index += 1
            return image_path, image
        else:
            raise StopIteration


# Παράδειγμα χρήσης των παραπάνω συναρτήσεων/κλάσεων:
if __name__ == "__main__":
    images = ImageLoader(directory_path="Brodatz", color=False)
    for path, image in images:
        if image is not None:
            image = normalize(image)
            cv2.imshow(path, image)     # Display the image using OpenCV
            cv2.waitKey(0)              # Wait for a key press to proceed to the next image
            cv2.destroyAllWindows()
