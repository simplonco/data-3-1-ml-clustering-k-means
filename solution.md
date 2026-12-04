---
title: "3.1 ML Clustering - K-means - Solution"
description: "Découvre le clustering et l'algorithme K-means avec scikit-learn, et apprends à choisir le nombre de clusters avec les méthodes Elbow et Silhouette."
show_toc: true
parent: "3.1 ML Clustering - K-means"
---

Voici une solution pour chaque étape du challenge « Flower power ». Ce n'est pas la seule possible : tu peux choisir d'autres colonnes pour tes graphiques ou une autre valeur de `random_state`. Les numéros de clusters (0, 1, 2…) peuvent alors changer : ils n'ont pas de signification, seul le regroupement des points compte.

## 1. Importer le dataset Iris

> Importe le dataset Iris. Il contient 3 espèces de fleurs (des iris) suivant leur longueur et largeur de pétale et de sépale.

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

link = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
df_iris = pd.read_csv(link)

print(df_iris.shape)
# (150, 5)
print(df_iris['species'].value_counts())
```

Sortie :

```text
species
setosa        50
versicolor    50
virginica     50
Name: count, dtype: int64
```

## 2. Entraîner un modèle à 3 clusters

> Entraîne ton modèle pour qu'il trouve 3 clusters à partir des 4 colonnes numériques.

On ne garde que les 4 colonnes numériques : la colonne `species` ne sert pas à l'entraînement (le clustering est non supervisé), seulement à comparer le résultat aux vraies espèces.

```python
X = df_iris[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]

modelKM = KMeans(n_clusters=3, random_state=3)
modelKM.fit(X)

print(modelKM.cluster_centers_)
# [[5.88360656 2.74098361 4.38852459 1.43442623]
#  [5.006      3.428      1.462      0.246     ]
#  [6.85384615 3.07692308 5.71538462 2.05384615]]
print(modelKM.labels_[:10])
# [1 1 1 1 1 1 1 1 1 1]
```

Les 4 colonnes sont toutes en centimètres et ont des ordres de grandeur proches : on peut ici se passer de la standardisation. Sur des colonnes d'unités différentes, standardise-les d'abord avec `StandardScaler` (ressource 2.2).
{:.alert-info}

## 3. Comparer les clusters et les espèces

> Produis une visualisation comparant le dataset de base avec les classes générées par le K-means. À gauche : les clusters et leurs centres ; à droite : les espèces.

Comme il faudra refaire les mêmes graphiques pour 2 et 4 clusters, on les regroupe dans une fonction. On affiche ici `petal_length` et `petal_width`, qui sont les colonnes d'indice 2 et 3 de `X` : il faut donc prendre les **mêmes colonnes 2 et 3** dans `cluster_centers_`, sinon les centres ne sont pas au centre des clusters.

```python
def compare_clusters(model, X, df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # À gauche : les clusters trouvés par le K-means
    ax1.scatter(X['petal_length'], X['petal_width'], c=model.labels_, cmap='viridis')
    # Colonnes 2 et 3 de cluster_centers_ = petal_length et petal_width
    ax1.scatter(model.cluster_centers_[:, 2], model.cluster_centers_[:, 3],
                c='green', marker='X', s=200)
    ax1.set_title(f"K-means ({model.n_clusters} clusters)")
    ax1.set_xlabel('petal_length')
    ax1.set_ylabel('petal_width')

    # À droite : les vraies espèces
    for species in df['species'].unique():
        subset = df[df['species'] == species]
        ax2.scatter(subset['petal_length'], subset['petal_width'], label=species)
    ax2.set_title("Espèces réelles")
    ax2.set_xlabel('petal_length')
    ax2.set_ylabel('petal_width')
    ax2.legend()

    plt.show()


compare_clusters(modelKM, X, df_iris)
```

![](images/solution-kmeans-3-clusters.png)

Pour chiffrer la ressemblance, tu peux croiser les espèces et les clusters avec `pd.crosstab` :

```python
print(pd.crosstab(df_iris['species'], modelKM.labels_))
```

Sortie :

```text
col_0        0   1   2
species
setosa       0  50   0
versicolor  47   0   3
virginica   14   0  36
```

Les setosa forment un cluster à elles seules. En revanche, versicolor et virginica se chevauchent : 17 fleurs sur 150 ne sont pas dans le « bon » cluster. Le K-means ne connaît pas les espèces, il regroupe seulement les points proches.

## 4. Modèle à 2 clusters

> Entraîne un autre modèle sur 2 clusters, puis affiche les mêmes graphiques.

```python
modelKM2 = KMeans(n_clusters=2, random_state=3)
modelKM2.fit(X)
compare_clusters(modelKM2, X, df_iris)

print(pd.crosstab(df_iris['species'], modelKM2.labels_))
```

Sortie :

```text
col_0        0   1
species
setosa       0  50
versicolor  47   3
virginica   50   0
```

Avec 2 clusters, le K-means sépare les setosa de toutes les autres fleurs : versicolor et virginica sont presque entièrement réunies dans le même cluster.

## 5. Modèle à 4 clusters

> Idem pour 4 clusters.

```python
modelKM4 = KMeans(n_clusters=4, random_state=3)
modelKM4.fit(X)
compare_clusters(modelKM4, X, df_iris)

print(pd.crosstab(df_iris['species'], modelKM4.labels_))
```

Sortie :

```text
col_0        0   1   2   3
species
setosa       0  50   0   0
versicolor  27   0   0  23
virginica    1   0  32  17
```

Le K-means trouve toujours exactement le nombre de clusters que tu lui demandes. Avec 4 clusters, les setosa restent groupées, mais versicolor et virginica sont découpées en 3 groupes qui ne correspondent à aucune espèce.

## 6. Méthode Elbow

> Évalue ton modèle en utilisant la méthode Elbow, entre 2 et 10 clusters : quel nombre de clusters semble optimal ?

```python
inertias = []
k_values = range(2, 11)
for k in k_values:
    model = KMeans(n_clusters=k, random_state=3)
    model.fit(X)
    inertias.append(model.inertia_)

for k, inertia in zip(k_values, inertias):
    print(k, round(inertia, 1))
```

Sortie :

```text
2 152.3
3 78.9
4 57.2
5 49.8
6 41.9
7 34.5
8 30.7
9 29.4
10 27.8
```

```python
plt.figure()
plt.plot(k_values, inertias, marker='o')
plt.title("Méthode Elbow")
plt.xlabel("Nombre de clusters")
plt.ylabel("Inertie")
plt.show()
```

![](images/solution-elbow.png)

L'inertie baisse toujours quand on ajoute des clusters : on cherche donc le point à partir duquel elle baisse beaucoup moins vite. La plus forte baisse a lieu entre 2 et 3 clusters (de 152 à 79), puis la courbe s'aplatit à partir de 3 ou 4. Le coude n'est pas très net : la méthode Elbow suggère **3 clusters**, peut-être 4. Comme on commence à 2 clusters, on ne voit pas la baisse entre 1 et 2, qui pourrait aussi former un coude.

## 7. Méthode Silhouette

> Évalue ton modèle en utilisant la méthode Silhouette, entre 2 et 10 clusters : quel nombre de clusters semble optimal ? Et toi, visuellement, si tu ne savais pas qu'il y avait 3 espèces, tu en aurais trouvé combien ?

```python
from sklearn.metrics import silhouette_score

scores = []
for k in k_values:
    model = KMeans(n_clusters=k, random_state=3)
    model.fit(X)
    scores.append(silhouette_score(X, model.labels_))

for k, score in zip(k_values, scores):
    print(k, round(score, 3))
```

Sortie :

```text
2 0.681
3 0.551
4 0.498
5 0.461
6 0.479
7 0.354
8 0.343
9 0.309
10 0.31
```

```python
plt.figure()
plt.plot(k_values, scores, marker='o')
plt.title("Méthode Silhouette")
plt.xlabel("Nombre de clusters")
plt.ylabel("Score Silhouette moyen")
plt.show()
```

![](images/solution-silhouette.png)

Le meilleur score Silhouette est obtenu avec **2 clusters** (0,681), loin devant 3 clusters (0,551). Ce n'est pas une erreur : sur les graphiques, on voit deux groupes bien séparés, les setosa d'un côté et un grand nuage versicolor + virginica de l'autre. Ces deux espèces se chevauchent tellement que, du point de vue des distances, elles forment presque un seul groupe.

Visuellement, sans connaître les espèces, tu aurais sans doute vu 2 groupes toi aussi. Il y a pourtant bien 3 espèces : elles se distinguent par des critères botaniques, pas seulement par la taille des pétales et des sépales. Les méthodes Elbow et Silhouette donnent une **indication**, pas une vérité : ici, elles ne sont même pas d'accord (3 pour Elbow, 2 pour Silhouette). C'est à toi de choisir le nombre de clusters, en croisant ces métriques avec ta connaissance du sujet.
{:.alert-info}
