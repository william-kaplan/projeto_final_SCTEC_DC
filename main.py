import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Importação dos dados
df = pd.read_csv('titanic.csv')
print("Dataset carregado com:", df.shape)
print(df.head())
print(df.info())
print(df.describe())

# Tratamento de dados: valores nulos, duplicados, tipagem
print("Valores nulos iniciais:", df.isnull().sum())
df.drop_duplicates(inplace=True)
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Fare'].fillna(df['Fare'].median(), inplace=True)
df.drop(['Cabin', 'Ticket', 'Name'], axis=1, inplace=True)
print("Após tratamento dataset com:", df.shape)
print("Valores nulos finais:", df.isnull().sum())

# Análise exploratória: estatísticas, groupby, filtros
print("Sobreviventes por gênero:", df.groupby('Sex')['Survived'].mean())
print("Sobreviventes por classe (Pclass):", df.groupby('Pclass')['Survived'].agg(['mean', 'count']))
print("Idade média por sobrevivência:", df.groupby('Survived')['Age'].mean())
print("Top 5 passagens mais altas:", df.nlargest(5, 'Fare')[['PassengerId', 'Fare', 'Survived', 'Pclass']])

# Visualizações geradas
plt.figure(figsize=(12, 8))

# Gráfico 1: Sobrevivência por classe
plt.subplot(2, 2, 1)
sns.barplot(data=df, x='Pclass', y='Survived', palette='Blues')
plt.title('Taxa de Sobrevivência por Classe')
plt.xlabel('Classe')
plt.ylabel('Taxa de Sobrevivência')
plt.xticks([0, 1, 2], ['1° Classe', '2° Classe', '3° Classe'])

# Gráfico 2: Sobrevivência por idade
plt.subplot(2, 2, 2)
df['Age_group'] = pd.cut(df['Age'], bins=[0, 18, 30, 50, 100], labels=['<18', '18-30', '30-50', '>50'])
sns.countplot(data=df, x='Age_group', hue='Survived')
plt.title('Distribuição de Idade por Sobrevivência')
plt.xlabel('Faixa Etária')
plt.ylabel('Quantidade')

handles, _ = plt.gca().get_legend_handles_labels()
plt.legend(handles, ['Não', 'Sim'], title='Sobreviveu')

# Gráfico 3: Sobrevivência por gênero
plt.subplot(2, 2, 3)
sns.countplot(data=df, x='Sex', hue='Survived', palette=['#d62728', '#2ca02c'])
plt.title('Quantidade de Sobrevivência por Gênero')
plt.xlabel('Gênero')
plt.ylabel('Quantidade')
plt.xticks([0,1], ['Masculino', 'Feminino'])

handles, _ = plt.gca().get_legend_handles_labels()
plt.legend(handles, ['Não', 'Sim'], title='Sobreviveu')

# Gráfico 4: Sobrevivência por Porto de Embarque
plt.subplot(2, 2, 4)
sns.barplot(data=df, x='Embarked', y='Survived', palette='magma')
plt.title('Sobrevivência por Porto de Embarque')
plt.xticks(ticks=[0,1,2], labels=['Southampton', 'Cherbourg', 'Queenstown'])
plt.xlabel('Porto de Embarque')
plt.ylabel('Taxa de Sobrevivência')

# Gerando gráfico e salvando com png
plt.tight_layout()
plt.savefig('graficos.png')  
plt.show()

print("Análise e imagens dos gráficos concluídas com sucesso.")
