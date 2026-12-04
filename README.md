---
title: "3.1 ML Clustering - K-means"
description: "Découvre le clustering et l'algorithme K-means avec scikit-learn, et apprends à choisir le nombre de clusters avec les méthodes Elbow et Silhouette."
show_toc: true
---

Découvre le k-means, un algorithme d'apprentissage permettant de grouper des données ! C'est un algorithme non supervisé, c'est-à-dire qu'on ne fournit pas de target. Les résultats sont donc parfois étonnants.

## Objectifs

- Comprendre la notion de clustering
- Comprendre le fonctionnement de l'algorithme du K-means
- Utiliser le K-means dans scikit-learn

## Pré-requis

Avoir validé la ressource suivante :

[Voir la ressource "2.3 ML - KNN pour la recherche de similarités"](https://simplonco.github.io/data-2-3-ml-knn-pour-la-recherche-de-similarites/)

## Urgence !

Dimanche soir. Tu décides de noyer ton vague à l'âme du week-end-qui-finit-déjà dans un végé-burger ou deux, et tandis que tu erres dans la ville tes pas te portent vers un _diner_ à l'aspect avenant.

Tu t'apprêtes à croquer dans ton sandwich lorsque deux jeunes premiers encore vêtus de leurs blouses médicales entrent dans le restaurant. Vaguement curieux·se, tu extrais mollement un écouteur de ton conduit auditif et tends l'oreille.

John* : Tout ça, comme budget ?! Mais combien de centres d'urgences est-ce que vous allez ouvrir dans la région ?  
Doug : Justement, c'est la question que nous nous posons, John ! Nous connaissons les zones de la région dans lesquelles il y a le plus de risques d'accidents, mais nous devons encore déterminer _combien_ de centres ouvrir, et _où_ les placer, pour couvrir le territoire de manière optimale.  
John : Ciel, mais ça doit vous faire un nœud au cerveau !

Tandis que les médecins rient de toutes leurs dents nombreuses et variées (ils sont neurochirurgiens), le mot « clustering » tourne dans ton esprit...

_Clustering... Clustering... Clustering..._

... soudain, la solution t'apparaît : il faut utiliser le k-means !

Lis la suite pour aider John et Doug à sauver le monde.

*_Bien que les deux médecins s'appellent probablement Maurice et Jean-Michel dans la vraie vie, tu décides de pimper leurs noms pour les besoins de l'intrigue._

## Clustering : le principe

Le **clustering** est une méthode d'**apprentissage non supervisé**, dont l'objectif est de trouver des patterns (motifs) dans les données (par exemple, en groupant des éléments selon des caractéristiques qu'ils partagent).

## K-means : le fonctionnement

Le **k-means** (ou k-moyennes, en français) fait partie des algorithmes de **clustering**, principe dont tu viens de voir l'organisation générale.

Tu peux regarder cette courte vidéo, très précise sur la détermination des centres des clusters :

**ESSENTIEL - Explication de K-means**

[https://www.youtube.com/watch?v=4b5d3muPQmA](https://www.youtube.com/watch?v=4b5d3muPQmA)
{:.alert-info}

> **Application réelle et limites**  
> Le clustering non supervisé permet de créer des groupes par similarité. Si on lui donne des photos d'identité à regrouper en 2 clusters, l'algorithme trouvera peut-être les hommes et les femmes. Ou alors les photos en noir et blanc et celles en couleurs. Ou bien les photos de face et de profil. **Les résultats ne sont donc pas toujours ceux attendus. C'est le principe même des algorithmes non supervisés.** Ça dépend d'où la similarité est la plus forte.
>
> Sur une base de données de clients, les entreprises regroupent souvent les clients pro et les clients particuliers. Le clustering permettra de trouver des similarités différentes, et peut-être plus fortes que ce découpage traditionnel. Par exemple les clients qui font des gros achats une fois par mois et ceux qui font de nombreux petits achats quotidiens, etc...

## Avec scikit-learn

**Scikit-learn** possède des modules et des méthodes permettant d'effectuer du **clustering** avec la méthode des **k-means**.

Il n'y a pas réellement de risque d'overfitting, car on ne sait pas exactement ce qu'on cherche. Donc le train-test-split est facultatif. La syntaxe reste globalement la même, sauf qu'on ne renseigne pas de target `y` à l'entraînement du modèle. On doit en revanche renseigner le nombre de clusters attendus.

```python
from sklearn.cluster import KMeans
modelKM = KMeans(n_clusters=2)
modelKM.fit(X)
```

L'algorithme KMeans, tout comme le KNN supervisé, se base sur la distance multidimensionnelle entre des points. Il réagit donc fortement à l'échelle. **Pour de meilleurs résultats, pense à standardiser tes données (`StandardScaler`, vu dans la ressource 2.2) avant de l'entraîner.**
{:.alert-info}

**Centre des clusters**  
Tu peux ensuite afficher les coordonnées du centre de chaque cluster obtenu. L'ordre des colonnes est le même que pour ton dataset `X`. L'ordre des clusters (en ligne) n'a pas d'importance car l'initialisation du modèle est aléatoire. Suivant les entraînements, tu obtiendras donc un ordre différent.

```python
print(modelKM.cluster_centers_)
```

```text
[[5.00566038 3.36981132 1.56037736 0.29056604]
 [6.30103093 2.88659794 4.95876289 1.69587629]]
```

**Initialisation non aléatoire**  
Pour avoir un modèle reproductible, tu peux bloquer l'initialisation sur une valeur non aléatoire. Tu peux choisir n'importe quelle valeur de `random_state` évidemment.

```python
from sklearn.cluster import KMeans
modelKM = KMeans(n_clusters=2, random_state=3)
modelKM.fit(X)
```

**Cluster d'appartenance**  
Pour chaque ligne de `X`, tu peux obtenir le cluster d'appartenance, c'est-à-dire celui qui a le centre de cluster le plus proche.

```python
print(modelKM.labels_)
```

**Inertie**  
L'inertie représente la notion d'éparpillement des points les uns par rapport aux autres. Un bon clustering a :

- une inertie inter-classe grande : les clusters sont bien séparés les uns des autres
- une inertie intra-classe petite : les points à l'intérieur d'un cluster sont denses

L'attribut `inertia_` donne l'inertie intra-classe : la somme des distances au carré entre chaque point et le centre de son cluster. Plus elle est petite, plus les clusters sont denses. C'est une valeur sans échelle, liée à la distance globale. Elle est difficile à interpréter, mais nous nous en servirons dans la méthode **Elbow**.

```python
print(modelKM.inertia_)
```

## Métriques

Les métriques et les scores habituels nécessitent de connaître des targets à l'avance. Ici, nous ne savons pas ce que nous allons obtenir. Il faut donc trouver de nouvelles métriques.  
Les deux principales sont **elbow** et **silhouette**.

**Méthode elbow**  
On fait varier le nombre de clusters et on cherche le coude (elbow en anglais), sur un graphique représentant l'inertie. C'est une méthode visuelle, mais pas très précise.

![](images/methode-elbow.png)

**Plus de détail ici**

[https://www.geeksforgeeks.org/elbow-method-for-optimal-value-of-k-in-kmeans/](https://www.geeksforgeeks.org/elbow-method-for-optimal-value-of-k-in-kmeans/)
{:.alert-info}

**Méthode Silhouette**

Le score Silhouette est plus précis. Chaque point obtient un score entre -1 et 1 :

- `-1` : le point est très mal placé, il devrait sans doute être dans un autre cluster
- `0` : il y a hésitation dans le cluster d'appartenance (2 clusters ou plus sont à la même distance)
- `1` : le point est bien plus proche des points de son cluster que de ceux du cluster voisin

On calcule ensuite la moyenne de l'ensemble des scores. Si elle est proche de 1, tous les points sont très proches de leurs clusters.

```python
# Ici, nous faisons une boucle pour afficher le score Silhouette
# pour un nombre de clusters entre 2 et 8
from sklearn.metrics import silhouette_score
for k in range(2, 9):
    modelKM = KMeans(n_clusters=k, random_state=3)
    modelKM.fit(X)
    print(silhouette_score(X, modelKM.labels_))
```

On cherche ensuite le score le plus élevé : c'est le nombre optimal de clusters.

![](images/methode-silhouette.png)

## Ressources

**K-means with scikit-learn**

[https://heartbeat.fritz.ai/k-means-clustering-using-sklearn-and-python-4a054d67b187](https://heartbeat.fritz.ai/k-means-clustering-using-sklearn-and-python-4a054d67b187)
{:.alert-info}

## Challenge - Flower power

![](images/chat-fleur.gif)

Source : [Giphy](https://giphy.com/gifs/WxcfdEjMmA2GjONFPA)

Avant d'aider John et Doug, entraîne-toi en effectuant un **clustering** utilisant le **dataset Iris**. Pour ce faire :

1. Importe [le dataset Iris](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv), c'est un grand classique de la data. Il contient 3 espèces de fleurs (des iris) suivant leur longueur et largeur de pétale et de sépale.
2. Entraîne ton modèle pour qu'il trouve 3 clusters à partir des 4 colonnes numériques.
3. Produis une visualisation comparant le dataset de base avec les classes générées par le K-means en t'inspirant de cette image. Tu peux prendre 2 dimensions de ton choix parmi les 4.
    - Sur le graphique de gauche, tu dois afficher les points avec des couleurs différentes pour chaque cluster d'appartenance, ainsi que le centre de chaque cluster bien en évidence (ici les croix vertes).
    - Sur le graphique de droite, tu dois afficher les points avec des couleurs différentes correspondant à leur espèce d'iris `species`.

![](images/kmeans-vs-especes.png)

Attention : le centre d'un cluster, comme son nom l'indique, est au centre du cluster. Si tu t'aperçois qu'il n'est pas au centre sur ton graphique, tu dois corriger ton code. Comme ici par exemple :
{:.alert-warning}

![](images/centres-mal-places.png)

C'est sans doute que tu ne prends pas les bonnes colonnes dans la matrice retournée par `modelKM.cluster_centers_`. En effet, cette matrice contient autant de colonnes, et dans le même ordre, que `X`. Suivant les colonnes que tu as décidé d'afficher sur le graphique, il faut penser à sélectionner les mêmes colonnes pour le centre des clusters.

{:start="4"}
4. Entraîne un autre modèle sur 2 clusters, puis affiche les mêmes graphiques.
5. Idem pour 4 clusters.
6. Évalue ton modèle en utilisant la méthode Elbow, entre 2 et 10 clusters : quel nombre de clusters semble optimal ?
7. Évalue ton modèle en utilisant la méthode Silhouette, entre 2 et 10 clusters : quel nombre de clusters semble optimal ? Et toi, visuellement, si tu ne savais pas qu'il y avait 3 espèces, tu en aurais trouvé combien ?

## Critères de réussite

- Le notebook contient la visualisation demandée.
- Les méthodes Elbow et Silhouette sont tracées entre 2 et 10 clusters, et tu commentes le nombre de clusters qu'elles suggèrent.

## Et John et Doug ?

Tu as maintenant tout ce qu'il faut pour les aider : chaque zone à risque devient un point (ses coordonnées géographiques), le K-means regroupe les zones proches, et le centre de chaque cluster indique où placer un centre d'urgences. Pour savoir _combien_ en ouvrir, il suffit de comparer plusieurs valeurs de `n_clusters` avec les méthodes Elbow et Silhouette, comme tu viens de le faire avec les iris.

---

[Voir la solution](solution){:.alert-info}
