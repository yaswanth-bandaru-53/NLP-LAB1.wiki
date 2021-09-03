# NLP-ICE-1

### Code

`# Importing Libraries
from bs4 import BeautifulSoup

import urllib.request

import nltk

from nltk.corpus import stopwords

from wordcloud import WordCloud

import matplotlib.pyplot as plt

response = urllib.request.urlopen('https://en.wikipedia.org/wiki/SpaceX')

html = response.read()

soup = BeautifulSoup(html,"html5lib")

text = soup.get_text(strip=True)

tokens = [t for t in text.split()]

freq = nltk.FreqDist(tokens)

freq.plot(10, cumulative = False)

wordcloud = WordCloud(width = 800, height = 800,
                background_color ='white',
                stopwords = stopwords,
                min_font_size = 10,max_words = 10).generate_from_frequencies(freq)
                     
plt.figure(figsize = (8, 8), facecolor = None)
plt.imshow(wordcloud)
plt.axis("off")
plt.tight_layout(pad = 0)
plt.show()

clean_tokens = tokens[:]

for token in tokens:

    if token in stopwords.words('english'):

        clean_tokens.remove(token)

freq = nltk.FreqDist(clean_tokens)

freq_lt_5 = []
freq_gt_5 = []

for key,val in freq.items():
    if val > 5:
        freq_gt_5.append(key)
    else:
        freq_lt_5.append(key) 

for less_freq_words in freq_lt_5:
    clean_tokens.remove(less_freq_words)

freq_final = nltk.FreqDist(clean_tokens)

freq_final.plot(10, cumulative = False)

wordcloud = WordCloud(width = 800, height = 800,
                background_color ='white',
                stopwords = stopwords,
                min_font_size = 10,max_words = 10).generate_from_frequencies(freq_final)
                     
plt.figure(figsize = (8, 8), facecolor = None)
plt.imshow(wordcloud)
plt.axis("off")
plt.tight_layout(pad = 0)
plt.show()
`

Questions:
1.   Why we use stop words? Why stop words are not necessary for NLP frequency distribution.
Stop words are used to eliminate words with little meaning, but they are also essential in certain scenarios, such as sentiment classification, to provide context. In frequency distributions, stop words are unnecessary as they cause data noise and reduce the accuracy of the prediction.
2.   Based on high frequency words what information you can extract from the graph?
We can understand a topic better by understanding the words that are appearing most frequently and what emotions are associated with it. 
3.   Can you provide different visualization for frequency distribution? If yes, please perform. If no, why?
Word Cloud without removing stop words

