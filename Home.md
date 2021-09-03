# NLP-ICE-1

# Code

`
##### Importing Libraries

from bs4 import BeautifulSoup

import urllib.request

import nltk

from nltk.corpus import stopwords

from wordcloud import WordCloud

import matplotlib.pyplot as plt

### 1. With Stop Words

##### connecting to website and fetching the response

response = urllib.request.urlopen('https://en.wikipedia.org/wiki/SpaceX')

html = response.read()

##### using beautifulsoup to clean the text

soup = BeautifulSoup(html,"html5lib")

text = soup.get_text(strip=True)

##### converting text to tokens

tokens = [t for t in text.split()]

##### counting word frequency

freq = nltk.FreqDist(tokens)

##### plotting words distribution

freq.plot(10, cumulative = False)

##### plotting word cloud

wordcloud = WordCloud(width = 800, height = 800,
                background_color ='white',
                stopwords = stopwords,
                min_font_size = 10,max_words = 10).generate_from_frequencies(freq)
                     
plt.figure(figsize = (8, 8), facecolor = None)
plt.imshow(wordcloud)
plt.axis("off")
plt.tight_layout(pad = 0)
plt.show()

### 2. Without Stop Words and less frequency words

##### cleaning tokens and removing stop words

clean_tokens = tokens[:]

for token in tokens:

    if token in stopwords.words('english'):

        clean_tokens.remove(token)

freq = nltk.FreqDist(clean_tokens)

##### getting words which occured less than 5 times

freq_lt_5 = []
freq_gt_5 = []

for key,val in freq.items():
    if val > 5:
        freq_gt_5.append(key)
    else:
        freq_lt_5.append(key) 

##### removing words which occured less than 5 times

for less_freq_words in freq_lt_5:
    clean_tokens.remove(less_freq_words)

##### counting the frequency

freq_final = nltk.FreqDist(clean_tokens)

##### plotting words distribution

freq_final.plot(10, cumulative = False)

##### plotting wordcloud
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

# Questions:
## 1.   Why we use stop words? Why stop words are not necessary for NLP frequency distribution.
Stop words are used to eliminate words with little meaning, but they are also essential in certain scenarios, such as sentiment classification, to provide context. In frequency distributions, stop words are unnecessary as they cause data noise and reduce the accuracy of the prediction.
## 2.   Based on high frequency words what information you can extract from the graph?
We can understand a topic better by understanding the words that are appearing most frequently and what emotions are associated with it. 
## 3.   Can you provide different visualization for frequency distribution? If yes, please perform. If no, why?

Word Cloud without removing stop words

![with_stopword](https://user-images.githubusercontent.com/77759534/131947485-c367da81-8d51-4746-8bdd-bbca48476dcb.JPG)

Word Cloud after removing stop words and less frequent words

![stopword_removed](https://user-images.githubusercontent.com/77759534/131947473-abc07925-c774-497c-a248-0cb41adbeff6.JPG)

### Team Members Github link

Tanuja: https://github.com/tanuja-polineni/NLP

Vandana: https://github.com/LakshmiVandanaNunna/ICE-1_WordFrequencyDistribution.git