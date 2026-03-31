import numpy as np
import matplotlib.pyplot as plt


class KMeansScratch:
	def __init__(self, n_clusters=4, max_iter=100, tol=1e-4, random_state=7):
		self.n_clusters = n_clusters
		self.max_iter = max_iter
		self.tol = tol
		self.random_state = random_state
		self.centers_ = None
		self.labels_ = None
		self.inertia_history_ = []

	def _initialize_centers(self, x):
		rng = np.random.default_rng(self.random_state)
		indices = rng.choice(x.shape[0], size=self.n_clusters, replace=False)
		return x[indices].copy()

	@staticmethod
	def _pairwise_distance(x, centers):
		# Euclidean distance between each sample and each center.
		diff = x[:, np.newaxis, :] - centers[np.newaxis, :, :]
		return np.sqrt(np.sum(diff ** 2, axis=2))

	def _assign_labels(self, x, centers):
		distance_matrix = self._pairwise_distance(x, centers)
		return np.argmin(distance_matrix, axis=1)

	def _update_centers(self, x, labels, old_centers):
		new_centers = np.zeros_like(old_centers)
		rng = np.random.default_rng(self.random_state)

		for k in range(self.n_clusters):
			cluster_points = x[labels == k]
			if cluster_points.shape[0] == 0:
				# If a cluster becomes empty, randomly pick a sample as fallback center.
				random_index = rng.integers(0, x.shape[0])
				new_centers[k] = x[random_index]
			else:
				new_centers[k] = np.mean(cluster_points, axis=0)

		return new_centers

	@staticmethod
	def _compute_inertia(x, labels, centers):
		sum_squared_distance = 0.0
		for k in range(centers.shape[0]):
			cluster_points = x[labels == k]
			if cluster_points.shape[0] == 0:
				continue
			diff = cluster_points - centers[k]
			sum_squared_distance += np.sum(diff ** 2)
		return float(sum_squared_distance)

	def fit(self, x):
		centers = self._initialize_centers(x)

		for iteration in range(1, self.max_iter + 1):
			labels = self._assign_labels(x, centers)
			new_centers = self._update_centers(x, labels, centers)

			inertia = self._compute_inertia(x, labels, new_centers)
			self.inertia_history_.append(inertia)

			center_shift = np.linalg.norm(new_centers - centers)
			centers = new_centers

			if center_shift < self.tol:
				print(f"Converged at iteration {iteration}, center shift: {center_shift:.6f}")
				break

		self.centers_ = centers
		self.labels_ = self._assign_labels(x, self.centers_)
		return self

	def predict(self, x):
		if self.centers_ is None:
			raise ValueError("Model has not been fitted yet.")
		return self._assign_labels(x, self.centers_)


def generate_data(n_samples=200, random_state=7):
	rng = np.random.default_rng(random_state)
	samples_per_cluster = n_samples // 4

	centers = np.array([
		[-3.5, -2.5],
		[3.0, -1.5],
		[-2.0, 3.5],
		[3.5, 3.0],
	])
	std = 0.8

	x_parts = []
	for center in centers:
		x_k = rng.normal(loc=center, scale=std, size=(samples_per_cluster, 2))
		x_parts.append(x_k)

	x = np.vstack(x_parts)

	# If n_samples is not divisible by 4, append extra random points near random centers.
	remain = n_samples - x.shape[0]
	if remain > 0:
		extra_center_idx = rng.integers(0, 4, size=remain)
		extra = centers[extra_center_idx] + rng.normal(0, std, size=(remain, 2))
		x = np.vstack([x, extra])

	return x


def plot_raw_data(x):
	plt.figure(figsize=(7.5, 6))
	plt.scatter(x[:, 0], x[:, 1], s=28, alpha=0.75, c="tab:gray", edgecolors="none")
	plt.title("Raw 2D Dataset (200 Samples)")
	plt.xlabel("Feature 1")
	plt.ylabel("Feature 2")
	plt.grid(alpha=0.25)
	plt.tight_layout()
	plt.savefig("origin_data.png", dpi=160)
	plt.show()


def plot_cluster_result(x, labels, centers):
	plt.figure(figsize=(7.8, 6.2))
	color_map = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

	for k in range(centers.shape[0]):
		cluster_points = x[labels == k]
		plt.scatter(
			cluster_points[:, 0],
			cluster_points[:, 1],
			s=30,
			alpha=0.82,
			c=color_map[k % len(color_map)],
			label=f"Cluster {k}",
			edgecolors="none",
		)

	plt.scatter(
		centers[:, 0],
		centers[:, 1],
		s=330,
		marker="X",
		c="black",
		linewidths=1.1,
		label="Cluster Centers",
	)

	plt.title("K-means Clustering Result (K=4)")
	plt.xlabel("Feature 1")
	plt.ylabel("Feature 2")
	plt.legend()
	plt.grid(alpha=0.22)
	plt.tight_layout()
	plt.savefig("cluster_output.png", dpi=160)
	plt.show()


def plot_inertia_curve(inertia_history):
	plt.figure(figsize=(7.3, 4.6))
	iterations = np.arange(1, len(inertia_history) + 1)
	plt.plot(iterations, inertia_history, marker="o", markersize=4.5, color="tab:purple")
	plt.title("Objective Value During Iterations")
	plt.xlabel("Iteration")
	plt.ylabel("Within-cluster Sum of Squares")
	plt.grid(alpha=0.25)
	plt.tight_layout()
	plt.savefig("loss_curve.png", dpi=160)
	plt.show()


def main():
	# 1) Generate a 2D dataset with 200 samples.
	x = generate_data(n_samples=200, random_state=7)

	# 2) Train from-scratch K-means (no sklearn KMeans).
	model = KMeansScratch(n_clusters=4, max_iter=100, tol=1e-4, random_state=7)
	model.fit(x)

	print("==== From-scratch K-means (No sklearn KMeans) ====")
	print(f"Total samples: {x.shape[0]}")
	print(f"Final iterations: {len(model.inertia_history_)}")
	print("Cluster centers:")
	print(model.centers_)

	# 3) Visualization.
	plot_raw_data(x)
	plot_cluster_result(x, model.labels_, model.centers_)
	plot_inertia_curve(model.inertia_history_)


if __name__ == "__main__":
	main()