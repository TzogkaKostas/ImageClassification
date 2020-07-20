import cv2, os
import numpy as np
from statistics import stdev
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score


def get_category(filename):
	if filename[0] == "W":
		category = 0
	elif filename[0] == "S":
		category = 1
	else:
		category = 2

	return category

def load_image(file_path, height, width):
	img = cv2.imread(file_path, cv2.IMREAD_COLOR)
	resized = cv2.resize(img, (height, width), interpolation = cv2.INTER_AREA)
	return resized

def load_images(data_path):
	X, y = [], []
	for file_name in os.listdir(data_path):
		file_path = os.path.join(data_path, file_name)

		image = load_image(file_path, 100, 100).flatten()
		category = get_category(file_name)

		X.append(image)
		y.append(category)

	return X, y

def PCA_image_space_visualization(points, data_path):
	fig, ax = plt.subplots()
	ax.scatter(points[:, 0], points[:, 1]) 

	for x, y, file_name in zip(points[:, 0], points[:, 1], os.listdir(data_path)):
		file_path = os.path.join(data_path, file_name)
	
		ab = AnnotationBbox(OffsetImage(load_image(file_path, 40, 40)), (x, y), frameon=False)
		ax.add_artist(ab)

	fig.savefig("../plot.jpg", dpi=1200)	

def print_evaluation(clf, X_train, y_train):
	accuracies = cross_val_score(clf, X_train, y_train, cv=5, scoring='accuracy')
	print ('Mean cross_val_score: ', np.mean(accuracies), accuracies)


X_train, y_train = load_images("../images")

transformer = PCA(n_components=2, random_state=2020)
X_train_pca = transformer.fit_transform(X_train)

# PCA_image_space_visualization(X_train_pca, "../images")


#################################### SVM ####################################
clf = LinearSVC(dual=False)
clf.fit(X_train, y_train)

print("SUPPORT VECTOR MACHINES:")
print_evaluation(clf, X_train, y_train)


#################################### SVM - PCA ####################################
clf = LinearSVC(dual=False)
clf.fit(X_train_pca, y_train)

print("SUPPORT VECTOR MACHINES (PCA):")
print_evaluation(clf, X_train_pca, y_train)
print("\n")



#################################### KNN ####################################
clf = KNeighborsClassifier(n_neighbors=1)
clf.fit(X_train, y_train)

print("KNN:")
print_evaluation(clf, X_train, y_train)

#################################### KNN - PCA ####################################
clf = KNeighborsClassifier(n_neighbors=1)
clf.fit(X_train, y_train)

print("KNN (PCA):")
print_evaluation(clf, X_train_pca, y_train)
print("\n")
